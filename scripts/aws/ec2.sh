#!/usr/bin/env bash
# Manage the project's GPU instance on AWS (g6e.xlarge: one L40S, 4 vCPUs, 32 GB RAM).
#
#   scripts/aws/ec2.sh launch            create the key pair, security group and instance (once)
#   scripts/aws/ec2.sh start | stop | status
#   scripts/aws/ec2.sh ssh [command]     a shell on the instance, or run one command there
#   scripts/aws/ec2.sh push              copy the code to the instance (never data/ or runs/)
#   scripts/aws/ec2.sh pull [run]        copy runs/<run> back, without the large last.pt
#   scripts/aws/ec2.sh terminate         delete the instance and its disk
#   scripts/aws/ec2.sh quota             GPU vCPU quota in each region, and pending increase requests
#
# Sign in first: aws login --profile her2. Override with AWS_PROFILE, AWS_REGIONS, INSTANCE_TYPE.
# launch tries each region in AWS_REGIONS that has GPU quota, and each zone in it, until one has
# capacity; the other commands find the instance in whichever region it was launched.
# The instance stops itself after an hour with no CPU activity, so a finished or crashed run
# does not burn credits overnight. On-demand g6e.xlarge is about $1.86 an hour; stopped, it
# costs only its disk (100 GB gp3, about $0.27 a day). Spot is not used: the account's spot GPU
# quota is 0, and in us-east-1 the spot price was within 15% of on-demand when this was written.
set -euo pipefail

PROFILE=${AWS_PROFILE:-her2}
REGIONS=${AWS_REGIONS:-us-east-1 us-east-2 us-west-2}
REGION=${REGIONS%% *}
TYPE=${INSTANCE_TYPE:-g6e.xlarge}
ROOT_GB=${ROOT_GB:-100}
NAME=pertflow
KEY_FILE="$HOME/.ssh/$NAME.pem"
KNOWN_HOSTS="$HOME/.ssh/${NAME}_known_hosts"
AMI_PARAM=/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id
ROOT=$(cd "$(dirname "$0")/../.." && pwd)

aws_() { aws --profile "$PROFILE" --region "$REGION" "$@"; }

# Point REGION at the region holding the instance, if there is one.
find_region() {
  local r
  for r in $REGIONS; do
    REGION=$r
    [ -z "$(instance_id)" ] || return 0
  done
  REGION=${REGIONS%% *}
}

instance_id() {
  aws_ ec2 describe-instances --output text --query 'Reservations[].Instances[].InstanceId' \
    --filters "Name=tag:Name,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped"
}

require_instance() {
  ID=$(instance_id)
  [ -n "$ID" ] || { echo "no $NAME instance; run: $0 launch" >&2; exit 1; }
}

public_ip() {
  aws_ ec2 describe-instances --instance-ids "$ID" --output text \
    --query 'Reservations[0].Instances[0].PublicIpAddress'
}

security_group() {
  aws_ ec2 describe-security-groups --filters "Name=group-name,Values=$NAME-ssh" --output text \
    --query 'SecurityGroups[0].GroupId' 2>/dev/null | grep -v None || true
}

allow_my_ip() {
  local sg ip
  sg=$(security_group)
  ip=$(curl -fsS https://checkip.amazonaws.com)
  aws_ ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 \
    --cidr "$ip/32" >/dev/null 2>&1 || true   # already allowed
}

ssh_() {
  require_instance
  allow_my_ip
  local ip
  ip=$(public_ip)
  [ "$ip" != "None" ] || { echo "instance is not running; run: $0 start" >&2; exit 1; }
  ssh -i "$KEY_FILE" -o UserKnownHostsFile="$KNOWN_HOSTS" -o StrictHostKeyChecking=accept-new \
    -o ServerAliveInterval=60 "ubuntu@$ip" "$@"
}

# Sets HOST before the caller builds rsync's arguments from it.
remote_host() {
  require_instance
  allow_my_ip
  HOST="ubuntu@$(public_ip)"
}

rsync_() {
  rsync -az -e "ssh -i $KEY_FILE -o UserKnownHostsFile=$KNOWN_HOSTS -o StrictHostKeyChecking=accept-new" "$@"
}

# Key pairs are per region: create one the first time, and import its public half elsewhere.
ensure_key_pair() {
  aws_ ec2 describe-key-pairs --key-names "$NAME" >/dev/null 2>&1 && return 0
  if [ -e "$KEY_FILE" ]; then
    local pub
    pub=$(mktemp)
    ssh-keygen -y -f "$KEY_FILE" > "$pub"
    aws_ ec2 import-key-pair --key-name "$NAME" --public-key-material "fileb://$pub" >/dev/null
    rm -f "$pub"
    echo "$REGION: imported key pair $NAME from $KEY_FILE"
  else
    aws_ ec2 create-key-pair --key-name "$NAME" --key-type ed25519 \
      --query KeyMaterial --output text > "$KEY_FILE"
    chmod 600 "$KEY_FILE"
    echo "$REGION: created key pair $NAME, private key at $KEY_FILE"
  fi
}

gpu_quota() {
  aws_ service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA \
    --query 'Quota.Value' --output text 2>/dev/null | cut -d. -f1
}

launch() {
  find_region
  [ -z "$(instance_id)" ] || { echo "a $NAME instance already exists in $REGION: $(instance_id)" >&2; exit 1; }
  local vcpus quota r
  vcpus=$(aws_ ec2 describe-instance-types --instance-types "$TYPE" --query 'InstanceTypes[0].VCpuInfo.DefaultVCpus' --output text)
  for r in $REGIONS; do
    REGION=$r
    quota=$(gpu_quota)
    if [ "${quota:-0}" -lt "$vcpus" ]; then
      echo "$REGION: GPU quota ${quota:-0} vCPUs, $TYPE needs $vcpus; skipping"
      continue
    fi
    launch_in_region && return 0
  done
  echo "no region in [$REGIONS] has capacity for $TYPE right now; retry later" >&2
  exit 1
}

launch_in_region() {
  ensure_key_pair

  if [ -z "$(security_group)" ]; then
    aws_ ec2 create-security-group --group-name "$NAME-ssh" \
      --description "SSH to the pertflow instance from the operator address" >/dev/null
    echo "$REGION: created security group $NAME-ssh"
  fi
  allow_my_ip

  local ami root_dev zones zone subnet err
  err=$(mktemp)
  ami=$(aws_ ssm get-parameter --name "$AMI_PARAM" --query Parameter.Value --output text)
  root_dev=$(aws_ ec2 describe-images --image-ids "$ami" --query 'Images[0].RootDeviceName' --output text)

  # L40S capacity is often short in one zone and free in another, so try each zone in turn.
  zones=$(aws_ ec2 describe-instance-type-offerings --location-type availability-zone \
    --filters "Name=instance-type,Values=$TYPE" --query 'InstanceTypeOfferings[].Location' --output text)
  ID=
  for zone in $zones; do
    subnet=$(aws_ ec2 describe-subnets --output text --query 'Subnets[0].SubnetId' \
      --filters "Name=availability-zone,Values=$zone" "Name=default-for-az,Values=true")
    [ "$subnet" != "None" ] || continue
    if ID=$(aws_ ec2 run-instances --image-id "$ami" --instance-type "$TYPE" --key-name "$NAME" \
        --subnet-id "$subnet" --security-group-ids "$(security_group)" \
        --block-device-mappings "DeviceName=$root_dev,Ebs={VolumeSize=$ROOT_GB,VolumeType=gp3,DeleteOnTermination=true}" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" \
        --query 'Instances[0].InstanceId' --output text 2>"$err"); then
      break
    fi
    echo "$zone: $(grep -o 'InsufficientInstanceCapacity\|[A-Za-z]*Exception\|[A-Za-z]*Error' "$err" | head -1)"
    ID=
  done
  rm -f "$err"
  [ -n "$ID" ] || return 1
  echo "launched $ID ($TYPE in $zone, $ami); waiting for it to run"
  aws_ ec2 wait instance-running --instance-ids "$ID"

  aws_ cloudwatch put-metric-alarm --alarm-name "$NAME-idle-stop" \
    --alarm-description "Stop the pertflow instance after an hour without CPU activity" \
    --namespace AWS/EC2 --metric-name CPUUtilization --dimensions "Name=InstanceId,Value=$ID" \
    --statistic Maximum --period 300 --evaluation-periods 12 --threshold 3 \
    --comparison-operator LessThanThreshold --treat-missing-data notBreaching \
    --alarm-actions "arn:aws:automate:$REGION:ec2:stop"
  echo "running at $(public_ip); idle-stop alarm set. Next: $0 push, then $0 ssh 'bash pertflow/scripts/aws/setup_remote.sh'"
}

cmd=${1:-status}
shift || true
[ "$cmd" = launch ] || find_region
case "$cmd" in
  launch) launch ;;
  start)
    require_instance
    aws_ ec2 start-instances --instance-ids "$ID" >/dev/null
    aws_ ec2 wait instance-running --instance-ids "$ID"
    echo "running at $(public_ip)" ;;
  stop)
    require_instance
    aws_ ec2 stop-instances --instance-ids "$ID" >/dev/null
    echo "stopping $ID" ;;
  status)
    echo "region $REGION"
    aws_ ec2 describe-instances --output table \
      --filters "Name=tag:Name,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
      --query 'Reservations[].Instances[].{id:InstanceId,state:State.Name,type:InstanceType,ip:PublicIpAddress,market:InstanceLifecycle}' ;;
  ssh) ssh_ "$@" ;;
  quota)
    for REGION in $REGIONS; do
      pending=$(aws_ service-quotas list-requested-service-quota-change-history-by-quota --service-code ec2 \
        --quota-code L-DB2E81BA --query "RequestedQuotas[?Status=='PENDING'||Status=='CASE_OPENED'].DesiredValue" --output text)
      echo "$REGION: $(gpu_quota) vCPUs${pending:+ (requested: $pending)}"
    done ;;
  push)
    remote_host
    rsync_ --exclude .venv --exclude data --exclude runs --exclude .git --exclude .claude --exclude __pycache__ \
      --exclude .ipynb_checkpoints "$ROOT/" "$HOST:pertflow/" ;;
  pull)
    run=${1:?usage: $0 pull <run name, e.g. d2000>}
    mkdir -p "$ROOT/runs/$run"
    remote_host
    rsync_ --exclude last.pt "$HOST:pertflow/runs/$run/" "$ROOT/runs/$run/" ;;
  terminate)
    require_instance
    read -r -p "Delete $ID and its disk, including data and runs on it? Type the id to confirm: " answer
    [ "$answer" = "$ID" ] || { echo "not confirmed"; exit 1; }
    aws_ ec2 terminate-instances --instance-ids "$ID" >/dev/null
    aws_ cloudwatch delete-alarms --alarm-names "$NAME-idle-stop"
    echo "terminating $ID" ;;
  *) sed -n '2,17p' "$0"; exit 1 ;;
esac
