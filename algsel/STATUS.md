# algsel: status and plans (23 December 2026)

**Question:** when a network could solve a task in either of two ways, what decides which one it learns, and does an easy clue help or hinder learning the harder way?

**Last tests:** finished 23 December, 03:09 (your time). Running now (cloud): how the help changes as the clue goes from 60% to 100% reliable. The Mac is idle.

## Tonight's results
- **The help-or-harm rule has clear limits.** It works unchanged on a harder version of the task (9 of 9 cases), but not in the transformer and not with the Adam optimiser.
- **With Adam, a clue only ever slows the harder task.** The size follows from how much error the clue removes. Confirmed.
- **In the transformer with plain SGD, a weak clue that is right 90% of the time speeds learning ×2.7.** Confirmed on 60 fresh networks; 56 were helped. This is the largest help so far.
- **On images (MNIST) there is no help at all.** I had predicted some. The main reason found: the hidden layer built for the clue cancels most of the benefit.

## Mistake found and fixed
The "no clue" group in the ×2.7 test first ran with the clue switched on. I reran that group correctly after seeing the other results, using the same test as planned. The software now blocks this kind of mistake, and no other experiment was affected.

## Confirmed earlier (pre-registered, fresh networks)
- When the two ways don't interact, the one learned faster alone wins.
- The optimiser decides the direction: SGD can help, Adam hinders.
- Help can be strong enough to let the slower way win.
- Stable mixtures follow a single cutoff on the clue's strength.

Nothing here has been replicated by anyone else.

## How far from a discovery
- **Possibly new:** a clue *speeding up* the harder task, and a tested rule for when. Two literature searches found neither, which doesn't prove it is new.
- **Missing:** an explanation that covers the transformer, and any example outside small synthetic tasks. The image result counts against a general claim.

## Next
1. Why a 90%-reliable clue helps the transformer more than a perfect one.
2. When the hidden layer cancels the help.
3. A second image task.
4. Write-up.

Details: `REPORT.md` (results), `LOG.md` (every prediction and outcome). No paid compute used.
