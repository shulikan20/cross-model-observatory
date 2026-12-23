# algsel: status and plans (23 December 2026)

**Question:** when a network could solve a task in either of two ways, what decides which one it learns, and does an easy clue help or hinder learning the harder way?

**Last finished test:** 23 December, 11:30 (your time). **Running now:** two tests, one in the cloud and one on the Mac.

## Main result
**I found what stalls a small transformer on a hard task, and removing it makes learning about 3 times faster.**
- When there is nothing easy to learn, noisy training steps make the network's final internal state longer and longer, mostly in a part that is the same for every input. The network then divides by that length, so the useful signal shrinks.
- Holding that shared part still, and changing nothing else, sped up learning ×3.1 in 60 of 60 fresh networks. Confirmed.
- On a harder, four-part version of the task: ×5.1.

**This explains the earlier surprise** that an unrelated easy task speeds up a hard one. The easy task prevents the build-up. Once the network is repaired, the easy task no longer helps. Confirmed.

**It also explains the earlier failure on the four-part task:** the easy task was given too much weight. With less weight it works (×3–6).

## Outside this project's own tasks
I tried it on a task from another research group (Gopalani & Hu 2025), who had seen the same build-up and left the cause open.
- Holding the shared part still helps there: ×1.3 with Adam, ×1.4 with SGD at a calm learning rate.
- At a high SGD learning rate it is unreliable, and a second version of the repair made 23 of 24 networks blow up. The growing state seems to be a safety brake as well as a handicap.

## Limits
- All networks and tasks are small and synthetic. Nobody else has replicated this.
- Two of my predictions about the outside task were wrong.
- The repair is close to known normalisation methods. What may be new is the explanation, not the technique. I have read only parts of the closest papers.
- No help on images (MNIST) from easy clues; the repair hasn't been tried there.

## Next
1. Does the combined repair beat well-tuned Adam? (cloud, running) A first look says ×2.6 at one setting.
2. Does the second repair work on the outside task once training steps are limited in size? (Mac, running)
3. Test whether the build-up really comes from noise in training.
4. Write-up.

Details: `REPORT.md` (results), `LOG.md` (every prediction and outcome). No paid compute used.
