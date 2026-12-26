from contextlib import redirect_stdout
import io
with redirect_stdout(io.StringIO()):
 from vs_report import rows,lines,get,kinds
import statistics
from pathlib import Path
assert len(rows)==45
def avg(kind,case,key='total_ms'):
 return statistics.mean(r[key] for r in get(kind,case))
def combo(kind,keys):
 return sum(avg(kind,key) for key in keys)
def rate(a,b):
 return (1-b/a)*100
with open('versus.md','w') as f,redirect_stdout(f):
 print("""# NCX 会话缓存对照测试

- PR 原版 [#10580](https://github.com/Niko1221/Strata/pull/10580) 为 `2f8ca5346`，基线 `69332f62e`，引擎 0.1.88。
- 同基线对照版将 #10580 的 3 文件补丁移到 `464a7bde8`。解决 4 个上下文冲突后，按文件核对全部 340 行新增、5 行删除均一致。缓存逻辑保持原样。
- 你的本地版本为 `230bfb177`，与同基线对照版共用 0.1.96 的其他目标文件。数据仅代表本地构建。
- 设备为 RTX 5070 Ti 16 GiB，RHEL 8.10，CUDA 12.9。Ultra + DMTP-5，BF16 KV，262272 上下文上限，4 GiB RAM、一个槽位，最小 1024 tokens，磁盘上限 16 GiB。#10580 设置 --conversation-cache-dir 和 --conversation-cache-gb 16。你的版本设置 --conversation-spill-dir、--conversation-spill-mib 16384、--conversation-spill-persist、--conversation-spill-idle-s 0。
- 顺序为同基线对照、你的版本、你的版本重启、同基线对照重启，再运行 PR 原版及其重启。各用独立目录，重启沿用前次缓存。未手动清除系统页缓存。配对请求均为温度 0，生成 4 tokens。
- 首轮 A 为 8K，B 为 32K。切回 A 时 RAM 槽位被保护，B 需要保存到磁盘。立即回到 B，再发出 8K 的 C 和 200 tokens 的 D，使 B 被正常淘汰，最后回到 B。第二轮先续聊 B，再换一组 token 重复上述序列。

## 端到端请求平均耗时

单位为毫秒，包含读盘、预填充和生成。重启续聊各 1 次，其他各 2 次。最后一列用同基线对照计算，正值表示你的耗时更短。

| 场景 | PR 原版 | 同基线对照 | 你的版本 | 节省时间 |
|---|---:|---:|---:|---:|""")
 for title,keys in [('首次 A',['A']),('首次 B',['B']),('切回 A 并保存 B',['RAM']),('立即切回 B',['pinned']),('上述两步合计',['RAM','pinned']),('切换到 C',['C']),('淘汰 B 并处理 D',['D']),('从磁盘恢复 B',['evicted']),('淘汰及恢复合计',['D','evicted']),('重启后续聊 B',['restart']),('七条请求合计，不含重启续聊',['A','B','RAM','pinned','C','D','evicted'])]:
  aa,bb,cc=[combo(k,keys) for k in kinds]
  print('| {} | {:.1f} | {:.1f} | {:.1f} | {:+.1f}% |'.format(title,aa,bb,cc,rate(bb,cc)))
 print("""
## 启动与输出

| 运行 | READY 秒 | 启动到首 token 秒 | 首请求复用 | 退出秒 |
|---|---:|---:|---:|---:|""")
 for n in ('port1','ours1','ours2','port2','pr1','pr2'):
  r=next(r for r in rows if r['run']==n)
  shutdown=next(l.split()[-1] for l in lines if l.startswith(n+' shutdown_s'))
  print('| {} | {:.3f} | {:.3f} | {} | {} |'.format(n,r['ready_s'],r['launch_first_s'],r['reuse'],shutdown))
 for kind in ('pr','port'):
  tests=[l for l in lines if l.startswith('COMPARE '+kind+' ')]
  print('\n{} 与你的版本输出完全相同的请求数为 {}/{}。'.format(kind,sum(' True ' in l for l in tests),len(tests)))
 print("""
## 逐次记录

port 为同基线对照，ours 为你的版本，pr 为 PR 原版。TTFT 和总耗时由客户端测量，预填充和解码由引擎报告，单位均为毫秒。READY 可能早于磁盘索引扫描完成。样本较少，不能推断长时间吞吐或物理 SSD 冷读性能。

| 运行 | 请求 | 输入 | 复用 | TTFT | 总耗时 | 预填充 | 解码 | 输出 token |
|---|---|---:|---:|---:|---:|---:|---:|---|""")
 for r in rows:print('| {run} | {case} | {n} | {reuse} | {ttft_ms} | {total_ms} | {pp_ms} | {decode_ms} | {tokens} |'.format(**r))
