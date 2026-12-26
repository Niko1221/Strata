## Comparing the NCX spill paths

Both implementations recovered the same 32,768-token prefix after switching chats and the same 32,769-token prefix after restart. The main difference was how long the next request waited while NCX saved the outgoing conversation.

I tested [#10580 at 2f8ca5346](https://github.com/Niko1221/Strata/pull/10580) on its original 0.1.88 engine. To isolate the cache implementation, I also applied the same 340 added and 5 removed lines to the 0.1.96 base at `464a7bde8`, resolving four context conflicts. The candidate was built locally at `230bfb177`. The table uses the matched 0.1.96 builds.

| Client request including four greedy tokens | #10580 on 0.1.96 | Candidate | Time saved |
|---|---:|---:|---:|
| Restore A from RAM while saving B to disk | 411 ms | 194 ms | 53% |
| Immediately return to B | 407 ms | 474 ms | −17% |
| Both switches together | 817 ms | 669 ms | 18% |
| Evict B to admit another chat, then return to B | 1,015 ms | 701 ms | 31% |
| Full seven-request sequence | 12.36 s | 11.92 s | 3.5% |

The synchronous implementation logged 180–190 ms to write 569–596 MiB. The candidate queues the write after taking the GPU snapshot. An immediate return can still wait for the pending write. The two-switch totals were 832/803 ms versus 726/612 ms. The eviction-and-return totals were 959/1,071 ms versus 682/721 ms.

Restart to first token took 32.54 s versus 32.52 s (one sample each). All 15 matched-base requests produced identical token IDs. The original 0.1.88 build matched 10/15, including differences on three requests with zero reuse. This comparison cannot attribute those differences to caching.

RTX 5070 Ti 16 GiB, RHEL 8.10, CUDA 12.9, Ultra + DMTP-5, BF16 KV, 262,272 context limit, 4 GiB RAM cache, one slot, 16 GiB spill budget, persistence enabled. One ABBA sequence with two runs per build of the seven-request workload plus one restart continuation per build. The original PR ran separately afterward. The OS page cache stayed enabled. These short runs measure switching latency. They do not establish sustained decode throughput or cold-storage speed.
