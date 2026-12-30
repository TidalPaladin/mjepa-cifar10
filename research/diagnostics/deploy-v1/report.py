# ruff: noqa: E501
import csv
import json
import statistics
from pathlib import Path


base = Path("/mnt/data/deploy-v1")


def save(name, rows):
    with (base / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


results = []
hrows = []
srows = []
grids = []
for n in "AJT":
    d = base / n

    def read(k):
        return json.loads((d / (k + ".json")).read_text())

    data = read("probe")
    times = read("timing")
    flips = read("flip")
    replay = read("replay")
    for g, v in read("grid").items():
        for i, s in v.items():
            grids.append(dict(model=n, grid=int(g), blocks=4 + 2 * int(i), us=statistics.median(s)))
    for bs, b in times.items():
        for k, z in data.items():
            elapsed = b[k]
            row = dict(
                model=n,
                batch=int(bs),
                policy=k,
                blocks=4 + 2 * z["loops"],
                **{label: val for label, val in z.items() if label != "hist"},
                **{f"exit{j + 1}": v for j, v in enumerate(z["hist"])},
                us=elapsed["us"],
                imgs=1e6 / elapsed["us"],
                batch_p50_ms=elapsed["p50"],
                batch_p95_ms=elapsed["p95"],
                peak_MiB=elapsed["MiB"],
                first_call_ms=elapsed["cold"],
                replay_us=statistics.median(replay[bs][k[-1]]) if k.startswith("F") else "",
                mismatches=elapsed.get("route_diff", ""),
                live_acc=elapsed.get("actual_avg", ""),
            )
            if k in flips:
                row.update(raw_flip=flips[k][0] * 100, adapt_flip=flips[k][2] * 100, gap=flips[k][3])
            results.append(row)
    if n == "T":
        continue
    with (d / "signals.csv").open() as f:
        rows = list(csv.DictReader(f))
    srows.extend(dict(model=n, **v) for v in rows)

    def sig(h, k):
        return next(v for v in rows if v["head"] == h and v["route"] == k and v["group"] == "all")

    glob = read("global")
    for h, z in glob.items():
        for j, v in enumerate(z["acc"]):
            k = "F" + str(j + 1)
            u = sig("H" + h, k)
            hrows.append(
                dict(
                    model=n,
                    head="H" + h,
                    exit=j + 1,
                    params=z["params"],
                    accuracy=v,
                    delta=v - glob["0"]["acc"][j],
                    auroc=float(u["auroc"]),
                    delta_auc=float(u["auroc"]) - float(sig("H0", k)["auroc"]),
                    sensitivity=float(u["sens95"]),
                    location=float(u["local"]),
                )
            )
save("frontier.csv", results)
save("heads.csv", hrows)
save("signals.csv", srows)
save("grids.csv", grids)
html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Frozen ViT exits</title>
<style>body{margin:30px auto;padding:0 18px;max-width:1000px;font:16px system-ui;color:#152a3d}select{font:inherit;padding:5px}h1{letter-spacing:-1px}svg{width:100%;margin-top:20px}p{line-height:1.5}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid #d8e0e8;padding:7px}td:first-child,th:first-child{text-align:left}small{color:#4b6076}label{display:inline-block;margin:6px 14px 6px 0}circle:hover{stroke:#000;stroke-width:2}</style>
<small>CIFAR-10 · SEED 0 · RTX 3090 · 250 W</small><h1>How much depth buys accuracy?</h1>
<p>Frozen EMA encoders, averaged CLS and visual features, independent ridge probes. Each marker represents a measured configuration. Lower latency is better. Lines connect tested budgets, without estimating unmeasured outcomes.</p>
<label>Batch <select id=b><option>1</option><option selected>32</option><option>512</option></select></label>
<label>Execution <select id=p><option value=F>Fixed depth</option><option value=I>Label-free entropy</option><option value=S>Supervised confidence</option><option value=G>Fixed CUDA graphs</option></select></label>
<label>Metric <select id=m><option value=avg>Accuracy</option><option value=raw_flip>Raw patch correspondence</option><option value=adapt_flip>Adapted correspondence</option></select></label>
<div id=chart></div><div id=table></div>
<p><small>The blue ring marks full A. F1–F4 execute 6, 8, 10 and 12 blocks. I and S numbers denote target mean exit index. Graph replay uses fixed resident shapes with an input copy. Routed results include active-batch compaction. Timing and accuracy use separate input batches.</small></p>
<script>const data=DATA;
const color={A:'#11649c',J:'#b53e1a',T:'#007665'},title={A:'A · Standard',J:'J · Looped',T:'T · Wide standard'};
function render(){
let graph=p.value==='G',xx=r=>graph?r.replay_us:r.us,yy=r=>r[m.value],rows=data.filter(r=>r.batch==+b.value&&r.policy[0]===(graph?'F':p.value)),min=Math.floor(Math.min(...rows.map(yy))-1),max=Math.ceil(Math.max(...rows.map(yy))+1),lo=Math.min(...rows.map(xx))*.95,hi=Math.max(...rows.map(xx))*1.04;
let X=x=>80+820*(x-lo)/(hi-lo),Y=y=>390-320*(y-min)/(max-min);
let baseline=data.find(r=>r.batch==+b.value&&r.model==="A"&&r.policy==="F4");lo=Math.min(lo,xx(baseline));hi=Math.max(hi,xx(baseline));min=Math.min(min,yy(baseline)-1);max=Math.max(max,yy(baseline)+1);
let s='<svg viewBox="0 0 960 465" role="img" aria-label="Quality against latency"><g font-size="14" fill="#41586c">';
for(let i=0;i<6;i++){let y=min+i*(max-min)/5,x=lo+i*(hi-lo)/5;s+='<path stroke="#dfE6ea" d="M80 '+Y(y)+'H900"/><text x="68" text-anchor="end" y="'+(5+Y(y))+'">'+y.toFixed(1)+'%</text><text x="'+X(x)+'" text-anchor="middle" y="414">'+x.toFixed(0)+'</text>'}
s+='<text x="490" y="449" text-anchor="middle">Microseconds per image</text></g>';
s+='<path d="M80 '+Y(yy(baseline))+'H900" stroke="#11649c" stroke-dasharray="5 5"/><circle r="8" fill="none" stroke="#11649c" cx="'+X(xx(baseline))+'" cy="'+Y(yy(baseline))+'"><title>A full depth</title></circle>';
let t='<table><tr><th>Encoder</th><th>Policy</th><th>Blocks</th><th>µs/image</th><th>Accuracy</th><th>Flip</th></tr>';
for(let [j,n] of ['A','J','T'].entries()){
let a=rows.filter(r=>r.model===n).sort((a,b)=>a.blocks-b.blocks);
s+='<text x="'+(80+270*j)+'" y="30" font-weight="bold" fill="'+color[n]+'">'+title[n]+'</text><polyline fill="none" stroke-width="2" stroke="'+color[n]+'" points="'+a.map(r=>X(xx(r))+','+Y(yy(r))).join(' ')+'"/>';
for(let r of a){s+='<circle fill="'+color[n]+'" cx="'+X(xx(r))+'" cy="'+Y(yy(r))+'" r="5"><title>'+n+' '+r.policy+' · '+xx(r).toFixed(1)+' µs · '+yy(r).toFixed(2)+'%</title></circle>';t+='<tr><td style="color:'+color[n]+'">'+title[n]+'</td><td>'+r.policy+'</td><td>'+r.blocks.toFixed(2)+'</td><td>'+xx(r).toFixed(1)+'</td><td>'+r.avg.toFixed(2)+'%</td><td>'+r.adapt_flip.toFixed(2)+'%</td></tr>'}}
chart.innerHTML=s+'</svg>';document.getElementById('table').innerHTML=t+'</table>'}
for(let field of [b,p,m])field.onchange=render;render()</script>"""
(base / "frontier.html").write_text(
    html.replace("const data=DATA;", "const data=" + json.dumps(results, allow_nan=False) + ";")
)
