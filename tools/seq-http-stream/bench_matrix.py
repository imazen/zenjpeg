#!/usr/bin/env python3
"""Run 432 isolated release HTTP cells, retaining per-cell run-heavy RSS evidence."""
import hashlib,itertools,json,os,re,subprocess,sys,time
from pathlib import Path
root,binary,wrapper=map(Path,sys.argv[1:4])
run_id=hashlib.sha256(binary.read_bytes()).hexdigest()
results=root/'matrix';results.mkdir(exist_ok=True)
state=root/'matrix-progress.json'
cells=list(itertools.product([(1920,1080),(3840,2160)],['420','444'],[0,1,4],['buffered','rgb','planar'],[10,100,500,0],[1,4,16]))
manifest=root/'matrix-manifest.json'
source_ids={str(root/f'photo-{w}x{h}.rgb'):hashlib.sha256((root/f'photo-{w}x{h}.rgb').read_bytes()).hexdigest() for w,h in [(1920,1080),(3840,2160)]}
expected={'binary_sha256':run_id,'source_sha256':source_ids,'required_cells':len(cells),'date_utc':'2026-12-05','host':os.uname().nodename,'rates_MB_decimal_s':[10,100,500,0],'http_chunk_bytes':{'10':16384,'100':16384,'500':262144,'0':262144},'sampling':['420','444'],'quality_input':90,'quality_output':82,'output_dri_rows':1,'aq':True,'huffman':'zenjpeg HuffmanStrategy::Fixed','tokio_workers':6,'max_adaptive_workers':6,'rss_scope':'complete isolated cell process, including resident source, calibration and independent oracles; not codec-only'}
if manifest.exists() and json.loads(manifest.read_text())!=expected:raise SystemExit('matrix identity changed: choose a fresh artifact directory or preserve/rename the earlier matrix')
manifest.write_text(json.dumps(expected,indent=2)+'\n')
completed=0
for (w,h),ss,dri,mode,rate,concurrency in cells:
 key=f'{w}x{h}-{ss}-d{dri}-{mode}-r{rate}-c{concurrency}'
 data=results/(key+'.jsonl');meta=results/(key+'.meta.json');log=results/(key+'.log')
 if meta.exists():
  m=json.loads(meta.read_text())
  rows=[json.loads(l) for l in data.read_text().splitlines()]
  if m['binary_sha256']!=run_id or len(rows)!=concurrency or not all(r['oracle_zune'] and r['oracle_jpeg_decoder'] for r in rows):raise SystemExit('invalid existing cell '+key)
  completed+=1;continue
 if data.exists():
  # Preserve failed/incomplete observations; never append them to a valid cell.
  data.rename(results/(key+f'.incomplete-{time.time_ns()}.jsonl'))
 state.write_text(json.dumps({'completed':completed,'required':len(cells),'pid':os.getpid(),'cell':key,'last_check_utc':time.strftime('%FT%TZ',time.gmtime()),'binary_sha256':run_id})+'\n')
 cmd=[str(wrapper),str(binary),str(root/f'photo-{w}x{h}.rgb'),str(w),str(h),str(root/'artifacts'),str(data),'cell',ss,str(dri),mode,str(rate),str(concurrency)]
 with log.open('w') as output:r=subprocess.run(cmd,stdout=output,stderr=subprocess.STDOUT)
 if r.returncode:
  state.write_text(json.dumps({'completed':completed,'required':len(cells),'pid':os.getpid(),'failure':key,'exit_code':r.returncode,'log':str(log),'last_check_utc':time.strftime('%FT%TZ',time.gmtime())})+'\n')
  raise SystemExit(f'FAILED {key}: {log}')
 rows=[json.loads(l) for l in data.read_text().splitlines()]
 if len(rows)!=concurrency:raise SystemExit('wrong stream count '+key)
 rss=re.search(r'peak-RSS ([0-9.]+)GiB',log.read_text())
 if not rss:raise SystemExit('missing run-heavy RSS '+key)
 meta.write_text(json.dumps({'cell':key,'binary_sha256':run_id,'run_heavy_peak_rss_gib':float(rss[1]),'streams':len(rows),'log':str(log),'command':cmd})+'\n')
 completed+=1
 print(f'{completed}/{len(cells)} {key}',flush=True)
state.write_text(json.dumps({'completed':completed,'required':len(cells),'pid':os.getpid(),'status':'complete','last_check_utc':time.strftime('%FT%TZ',time.gmtime()),'binary_sha256':run_id})+'\n')
