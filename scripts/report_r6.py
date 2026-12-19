"""Build a self-contained Chinese results report from scripts.analyze_r6 outputs."""
import base64
import csv
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED
import cv2
from src.r6 import RUNS

root=RUNS/'formal'
out=RUNS.parent/'analysis/r6'
plan=json.loads((root/'plan.json').read_text())
ev=plan['evaluation']
methods='DEFHKLMP'
sizes=['04','08','12','16']
def load(name):
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
models=load('models')
levels=load('levels')
dist=load('distance')
effects=load('effects')
def rec(job,label='last',mode='argmax'):
    return next(x for x in models if (x['job'],x['label'],x['mode'])==(job,label,mode))
def table(header,rows):
    tr=lambda vals,tag:'<tr>'+''.join(f'<{tag}>{x}</{tag}>' for x in vals)+'</tr>'
    return '<div class="scroll"><table><thead>'+tr(header,'th')+'</thead><tbody>'+''.join(tr(row,'td') for row in rows)+'</tbody></table></div>'
def photo(job,stage,clip,frame,text):
    f=root/job/stage/(clip+'.mp4')
    cap=cv2.VideoCapture(str(f))
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame if frame>=0 else n+frame)
    ok,bgr=cap.read()
    cap.release()
    if not ok:raise ValueError(f)
    raw=base64.b64encode(cv2.imencode('.png',bgr)[1]).decode()
    return f'<figure><img src="data:image/png;base64,{raw}" alt="{text}"><figcaption>{text}</figcaption></figure>'
def grid(items):
    return '<div class="evidence">'+''.join(photo(*z) for z in items)+'</div>'
def bar(x):
    return f'<span class="bar" style="--v:{x:.3f}%">{x:.1f}%</span>'
parts=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>R6 · 从单关掌握到新关迁移</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#18312f;background:#f4f5ef;font:16px/1.8 system-ui,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1060px;padding:4vw;margin:auto}header,section{padding:clamp(17px,3vw,35px);margin-bottom:20px;background:white;border-radius:16px}
header{background:#103e39;color:#f4fff9}header small{color:#abe7ce;letter-spacing:1px}h1{font-size:clamp(26px,4vw,41px);line-height:1.3}
h2{font-size:23px;line-height:1.4;margin:0 0 14px}h3{font-size:18px;margin-bottom:0;color:#096553}
strong{color:#066855}p{margin:12px 0}.note,figcaption{font-size:14px;color:#44625c}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
th,td{padding:7px 10px;border-bottom:1px solid #d7e0dd;text-align:right}th{color:#35635b;background:#eef5f1}
td:first-child,th:first-child{text-align:left;font-weight:650}tbody tr:hover{background:#f1f7f5}
.bar{display:block;min-width:92px;padding-right:5px;background:linear-gradient(to right,#bce9d9 var(--v),#f2f6f4 var(--v))}
figure{margin:0}img{width:100%;max-width:256px;border-radius:6px}.evidence{display:grid;gap:14px;grid-template-columns:repeat(3,1fr)}
@media(max-width:550px){.evidence{grid-template-columns:1fr}figure{display:flex;gap:12px;align-items:center}img{width:48%}}
@media print{body{background:white}main{padding:0}section,header{padding:8px}h2,h3{break-after:avoid}figure,tr{break-inside:avoid}th,td{padding:4px}header{background:white;color:#103e39}.scroll{overflow:visible}}
</style><main><header><small>马里奥纯在线强化学习　/　R6　/　2026.12.19</small>
<h1>训练更多关卡，模型能走多远？</h1>
<p>16 关组在部分新地图上走得更远，但 32 个模型都没有打通 11 个主测试关中的任何一关。已有技能也受到影响，第一世界一命连过的比例从 75% 降到 1.25%。</p>
<small>8 种 PPO 配置 × 4 档关卡数　·　390,070,272 次训练决策　·　165,120 局评估</small></header>
<section><h2>01　固定总步数时，第一世界连打能力明显下降</h2>
<p>各方法从同一随机初始化开始，共享落地奖励、8 个动作和像素网络。训练地图从世界 1 逐步扩到世界 1～4，每组 12,189,696 步。下表比较末次权重。确定性执行每步选择概率最高的动作，采样执行按策略概率抽取动作。</p>''']
add=parts.append
rows=[]
for n in sizes:
    a=[rec(k+n) for k in methods]
    b=[rec(k+n,mode='sample') for k in methods]
    rows.append([int(n),bar(mean(float(r['train_pct']) for r in a)),bar(mean(float(r['world1_pct']) for r in a)),
                 str(sum(int(r['continuous']) for r in a))+'/240',str(sum(int(r['continuous']) for r in b))+'/240',
                 str(sum(int(r['variants']) for r in a))+'/3,840'])
add(table(['训练关数','训练关单打','世界 1 单打','连打 · 确定性','连打 · 采样','世界 5～8 · 确定性'],rows))
add('''<p class="note">单打均为确定性，从各关关首独立开始。世界 1 单打每档 960 局。连打一命从 1-1 连过四关，正常到达 2-1，跳关无效。每档汇总 8 种不同方法。世界 5～8 包括 11 个主测试关和 5 个相似布局关。</p>
<h3>哪些技能在掉分？</h3>
<p>16 关组的 1-4 仍有 238/240，1-1 仅 32/240，1-2 为 67/240，1-3 为 68/240。对比 4 关组的 240、240、180、240，退步集中在前三关。单看训练关总分还会混入新增地图的难度差异。</p>
<h3>能否归因于多任务干扰？</h3>
<p>每关平均预算固定为 761,856 步时，取对应检查点在第一世界的同一套开发开局，4、8、12、16 关组分别通过 184、98、183、202 局，每档 480 局。只看每关严格均分的 D、E、H、L，分别为 96、66、74、108 局，每档 240 局。随规模扩大单调下降的现象消失。</p>
<p><strong>每关投入减少是值得优先检验的解释。</strong>这个补充对比同时改变总步数和学习率进度，自适应组的各关份额也不相等。它不能独立证明干扰或遗忘。开发成绩只在同一批开发开局之间比较。</p></section>
<section><h2>02　通关率为零，仍能看出局部进展</h2>
<p>末次权重在 11 个主测试关确定性执行 0/10,560，采样执行 0/10,560。其中确定性执行死亡 8,892 局、游戏超时 1,668 局。开发选优和等平均预算的检查点也都未通过主测试关。</p>
<p>下表按同方法、同关、同开局相减，显示最远横坐标差的中位数。每个单元格汇总 8 种方法 × 30 个开局。横坐标只在同关内比较，城堡循环和换房可能影响坐标，距离不能代替通关。</p>''')
rows=[]
for t in ev['primary_levels']:
    def delta(n,l='last',m='argmax'):
        return next(float(r['median_delta']) for r in dist if (r['label'],r['mode'],r['task'],r['contrast'])==(l,m,t,n+'-04'))
    pos=sum(float(x['median_delta'])>0 for x in dist if x['task']==t and x['label']=='last' and x['mode']=='argmax' and len(x['contrast'])==7 and '16-' in x['contrast'])
    rows.append([t]+[f'{v:+g}' for v in (delta('08'),delta('12'),delta('16'),delta('16',m='sample'),delta('16',l='matched'))]+[str(pos)+'/8'])
add(table(['主测试关','8−4','12−4','16−4','16−4 采样','16−4 等预算','16−4 正向方法'],rows))
add('''<p class="note">未标注的列使用末次确定性策略。最后一列按方法各自 30 局差值的中位数计数。</p>
<p><strong>6-3 的信号最一致。</strong>16 关相对 4 关，确定性和采样的配对差分别为 +110、+112，两个模式下 8 种方法的中位数都提高。6-2 的确定性也有 8 种方法提高。8-1 的 12 关组为 +230，16 关组却只有 +7，地图数量与推进距离没有稳定的单调关系。</p>
<h3>相似布局的迁移有多强？</h3>''')
rows=[]
for lab,tag in [('last','末次'),('best','开发选优'),('matched','等平均预算')]:
 for m,mode in [('argmax','确定性'),('sample','采样')]:
    nums=[sum(int(x['wins']) for x in levels if (x['label'],x['mode'],x['task'])==(lab,m,t)) for t in ev['variant_to_source']]
    rows.append([tag+' · '+mode,*nums,str(sum(nums))+'/4,800'])
add(table(['评估条件',*ev['variant_to_source'],'合计'],rows))
add('''<p>末次确定性 43 次通关中，40 次来自 5-3，另 3 次来自 6-4，全部 6-4 成功来自 D16。5-3 和 6-4 分别对应已训练的 1-3 和 1-4。L12 在等平均预算采样中还通过一次 5-4。相似布局只提供了迁移机会，成功机制需要进一步对照。</p>''')
add(grid([('D16','last','argmax-5-3-50001-2',-1,'D16 · 5-3 触旗'),('D16','last','argmax-6-4-50033-0',-1,'D16 · 6-4 到达城堡终点'),('L12','matched','sample-5-4-64251-1',-1,'L12 · 5-4 等预算采样通关')]))
add('''</section><section><h2>03　哪项改动值得保留？</h2>
<p>在同一训练规模下，固定其他两项开关，计算开启减关闭的四组配对差，再取均值。下表单位为百分点，针对训练关独立起点的末次确定性通关率。主测试关的全部配对差均为零。</p>''')
rows=[]
for key,tag in [('curriculum','失败率课程'),('entropy','自适应熵'),('normalization','分关优势归一化'),('bundle','K 减 H')]:
    rows.append([tag]+[f"{mean(float(x['train_pct']) for x in effects if (x['factor'],x['size'],x['mode'],x['label'])==(key,str(int(n)),'argmax','last')):+.2f}" for n in sizes])
add(table(['比较','4 关','8 关','12 关','16 关'],rows))
add('''<p>失败率课程在四档中的平均差值均为负，但单独配对有正有负。16 关档中 F−D 为 −19.8，P−L 为 +3.8。自适应熵在 8 关档正向最明显，分关归一化在 8 关档四对全部下降。K 与 H 同时改变三项，只能比较组合。</p>
<h3>更多交互没有打破停滞</h3>
<p>F04 和 K04 都把 6,639,616 步分给 1-3，占各自总预算 54.5%，训练中都没通过。末次确定性共 60 局全部超时，最远 x 在 1159～1164，末 100 次决策合计 6,000 次没有水平输入。只增加分关归一化的配对组 M04、P04 分别投入约 296 万、310 万步，均 30/30。困难导致更多分配，不能反过来断言多分配造成了失败。</p>
<h3>分关全过也可能无法连打</h3>
<p>E08 的世界 1 分关成绩为 120/120。连打 30 局全部通过前三关，然后在 1-4 最远 x=1298 处死亡。对照同一权重的采样执行，20/30 一命连过。录像可见两种进入方式的计分、计时及画面历史存在差异。具体因果仍需控制入口时机、画面和动作随机性。</p>''')
add(grid([('K04','last','argmax-1-3-50000-0',-7,'K04 · 1-3 超时前，停在飞龟附近'),('E08','last','argmax-1-4-50000-0',5,'E08 · 独立进入 1-4，最终过关'),('E08','last','argmax-continuous-50000-0',-7,'E08 · 连打进入 1-4，死亡前的火棒区域')]))
add('''<h3>不同关卡需要不同诊断</h3>
<p>2-2 的训练记录有 144/134,825 局通过，末次确定性 0/720，采样只有 L08 成功一次。2-1 则为 5/720、31/720。4-4 训练期间 0/23,926，末次两种执行均 0/240。2-2 可以对照水下位移奖励，4-4 先检查路线循环和首次有效探索。</p></section>
<section><h2>04　32 个模型怎么选</h2>
<p>第一世界演示优先用 M04，两种执行均 30/30。八关任务中，E08 的分关确定性成绩最高，但连打不稳定。K08 的分关成绩仅少一局，确定性连打 29/30。观察相似布局迁移可用 D16。以上均指末次模型，各自只训练一个种子。</p>
<p class="note">D 为统一基线。E 加自适应熵，F 加失败率课程，H 加分关归一化，K 为 F+E，L 为 H+E，M 为 F+H，P 三项全开。所有组都有落地结算。表中“连打”和“相似关”按确定性 / 采样排列。</p>''')
rows=[]
for n in sizes:
 for k in methods:
    a,b=rec(k+n),rec(k+n,mode='sample')
    rows.append([k+n,bar(float(a['train_pct'])),bar(float(b['train_pct'])),bar(float(a['world1_pct'])),a['continuous']+' / '+b['continuous'],a['variants']+' / '+b['variants']])
add(table(['末次模型','训练关确定性','训练关采样','世界 1 确定性','连打各 30 局','相似关各 150 局'],rows))
add('''</section><section><h2>05　下一步，先区分执行问题和学习问题</h2>
<p>先冻结 E08、K08、P08。对比 1-4 关首启动、从 1-1 连打进入、进入 1-4 后才切换采样三种条件。统一评估开局，记录进入时刻、动作、最远位置和死亡区域。若只切换最后一关的执行方式就能稳定改善，下一步优先研究进入状态变化下的鲁棒性。随后在 6-3 对比同一方法 4 关与 16 关的到达位置分布及死亡区域，用额外训练种子检验可重复性。</p>
<h3>复核与限制</h3>
<p class="note">核对了 32 组训练计划、实际调度、权重哈希、开局、动作计数、成绩与录像文件。开发 38,400 局，末次与选优各 51,840 局，补充评估 23,040 局。共 20 组最佳权重就是末次；16 关组等预算列复用末次，不能重复计作独立证据。视频抽样查看，未逐帧解码所有录像。终测没有跳关。E16 选优权重的 8 局 4-4 出现 x=65,533 或 65,534，标记为可疑坐标，不当作长距离推进；不涉及 11 个主测试关。每格仅训练种子 11，30 个开局不能代替多种子训练。主测试关本轮未参与训练或选模，项目历史上已有跨世界评估。</p>
<p class="note">复算入口为 python3 -m scripts.analyze_r6。原始运行目录 runs/r6/formal，录像按组别、评估阶段和开局保存。相似布局分组沿用实验前的 docs/R6_32.md。</p></section></main></html>''')
(out/'R6.html').write_text(''.join(parts),encoding='utf8')
with ZipFile(out/'R6-analysis.zip','w',ZIP_DEFLATED) as z:
    for f in sorted(out.glob('*.csv'))+[out/'R6.html',out/'audit.json',root/'plan.json',root/'complete.json',RUNS.parents[1]/'docs/R6_32.md',Path(__file__),Path(__file__).with_name('analyze_r6.py')]:
        z.write(f,f.name)
