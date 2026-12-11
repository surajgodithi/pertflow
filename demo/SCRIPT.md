PERTFLOW | 5-MINUTE SCRIPT

SURAJ | 0:00–2:30

[Title | PertFlow, with our names. Hold briefly.]

Hi, I'm Suraj, and this is Tuhin. Our project is called PertFlow.

[1. The problem | Press Play: the gene dimmer turns down, then the two groups of cells move. Labelled as an illustration.]

Our question: when you turn down one gene, can you predict how a whole population of cells responds? Turning down means a knockdown: the gene's activity drops, but it isn't switched off.

Look at these two groups. On the left, every cell shifts by the same amount. On the right, some shift more and some barely move. The average is the same, but the story is different. If all you care about is the average, that's fine. If you care about whether most cells responded or only a few did, the average can't tell you that.

Simple models are also harder to beat than you might think. In one Nature Methods benchmark, none of the deep learning models tested beat the simple baselines. So we wanted to start with a strong baseline and see what we could add to it.

[2. Why Flow Matching | Two rows: diffusion on top, flow matching below. Point at the starting box in each row.]

A talk from Xaira in our class got us interested in virtual cells and diffusion. Then Peter introduced flow matching, and it gave us a way to frame the problem. In the top row, a diffusion model generates a cloud of cells by starting with random noise and gradually removing it. But we already had a useful starting point: the cells before the change. That's the bottom row. Flow matching can start from those real cells and move them. Diffusion was another option. We didn't compare the two head to head.

[3. What Flow Matching Looks Like | Fictional dots, ridge on the left, flow on the right. Optional: press Replay.]

Think of each dot as a cell. On the left, ridge gives every dot the same shift, so the cloud moves but keeps its shape. On the right, flow matching lets the arrows differ depending on where a dot starts, so the shape can change, too. Both clouds end up with the same center. Those arrows show how the model moves the dots. We didn't track individual cells over time.

Tuhin will show how we put those two ideas together and what we got.

TUHIN | 2:30–5:00

[4. What We Built | Ridge + Flow = PertFlow. Then the data split bar and the STRING card.]

We used a public dataset with measured responses to about 1,800 gene knockdowns. We held 366 of them out of training, so when we tested the models, we had real measurements to compare against for changes the models hadn't seen.

Instead of asking flow matching to predict the whole response on its own, we gave it ridge's prediction as a starting point. Ridge handles the shared shift. Flow learns the extra adjustment for each cell. Both models got the same information about the genes from STRING, a map of which proteins are connected. That made the comparison about what the flow model added.

[5. Results | Two scorecards. Left card first, then right.]

The average response barely improved. The correlation with the measured average shifts went from 0.271 to 0.280. The clearer gain was in how well we matched the whole population. Energy distance, which compares the predicted cloud with the measured cloud, dropped from 0.593 to 0.548. Lower is better. That's about an 8 percent drop in that score, not an 8 percent gain in accuracy.

There are limits. Both models still tend to predict too small a shift when the real response is strong. And across our experiments, changing how we represented the genes helped more than switching from ridge to flow.

So the takeaway is modest: ridge was already strong, and flow helped us get closer to the measured population without changing the average prediction much. Thanks.

Benchmark citation (slide 1 footer): Ahlmann-Eltze, Huber & Anders, "Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines," Nature Methods (2025). https://www.nature.com/articles/s41592-025-02772-6
