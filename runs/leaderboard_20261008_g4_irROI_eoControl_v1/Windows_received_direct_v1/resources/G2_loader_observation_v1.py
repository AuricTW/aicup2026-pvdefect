"""Observe exact loaded native metadata and Python source/installed RECORD bindings."""
import base64,csv,datetime,hashlib,io,json,os,re,sys
from pathlib import Path

def observe(root,p,tag):
 raw=Path('/proc/self/maps').read_text();(root/f'maps_{tag}.txt').write_text(raw)
 inv=json.loads((Path(p['guest_root'])/'inputs/native_inventory.json').read_text())
 native={x['path']:x for x in inv['candidates']};paths={}
 for line in raw.splitlines():
  row=line.split(None,5)
  if len(row)<6 or not row[5].startswith('/') or not re.search(r'\.so(?:\.|$)',row[5]):continue
  deleted=row[5].endswith(' (deleted)');q=Path(row[5].removesuffix(' (deleted)')).resolve()
  x=paths.setdefault(str(q),dict(path=str(q),mapped_inodes=[],deleted=deleted,inside_python_roots=any(q.is_relative_to(Path(v)) for v in p['visible_site_roots'])))
  x['mapped_inodes'].append(int(row[4]))
 for path,x in paths.items():
  st=Path(path).stat();x.update(bytes=st.st_size,inode=st.st_ino,mtime_ns=st.st_mtime_ns,mapped_inodes=sorted(set(x['mapped_inodes'])))
  ref=native.get(path);x['verified_inventory_match']=(not x['deleted'] and bool(ref) and ref['bytes']==st.st_size and ref['stat_inode']==st.st_ino and ref['stat_mtime_ns']==st.st_mtime_ns and x['mapped_inodes']==[st.st_ino]) if x['inside_python_roots'] else None
 metadata=json.loads((Path(p['guest_root'])/'inputs/all_visible_distribution_RECORDs_v1.json').read_text())
 sources={};record_checks=[]
 for d in metadata['packages']:
  record=Path(d['distribution_id']);b=record.read_bytes();record_checks.append(dict(path=str(record),matches=len(b)==d['bytes'] and hashlib.sha256(b).hexdigest()==d['SHA']))
  for rel,h,n in csv.reader(io.StringIO(base64.b64decode(d['RECORD_base64']).decode())):
   if h and rel.endswith('.py'):
    q=(record.parent.parent/rel).resolve();sources[str(q)]=dict(SHA=base64.urlsafe_b64decode(h.split('=',1)[1]+'===').hex(),bytes=int(n),distribution_id=str(record))
 loaded=[]
 for name,m in sorted(sys.modules.items()):
  file=getattr(m,'__file__',None)
  if not file or not str(file).endswith('.py'):continue
  q=Path(file).resolve();inside=any(q.is_relative_to(Path(v)) for v in p['visible_site_roots'])
  if not inside:continue
  b=q.read_bytes();ref=sources.get(str(q));cache=getattr(m,'__cached__',None)
  loaded.append(dict(module=name,path=str(q),bytes=len(b),SHA=hashlib.sha256(b).hexdigest(),matches=bool(ref) and len(b)==ref['bytes'] and hashlib.sha256(b).hexdigest()==ref['SHA'],reference=ref,cached=cache,cached_file_exists=bool(cache and Path(cache).exists())))
 out=dict(at_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),native_paths=list(paths.values()),active_source_bindings=loaded,
  all_native_mappings_match=bool(paths) and all(x['verified_inventory_match'] for x in paths.values() if x['inside_python_roots']),
  all_active_source_bindings_match=bool(loaded) and all(x['matches'] and not x['cached_file_exists'] for x in loaded) and all(x['matches'] for x in record_checks),
  RECORD_checks=record_checks,scope='Actual native paths/metadata and Python source against frozen installed RECORDs. External OS/driver libraries only recorded; no publisher or host-health attestation.')
 (root/f'loader_observation_{tag}.json').write_text(json.dumps(out,indent=2));return out
