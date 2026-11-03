import json, os, sys, time, threading, urllib.request, urllib.error, queue
from pathlib import Path
DEST=Path('/home/mch/dev/models/DeepSeek-V4.1-Flash-1017')
API='https://modelscope.cn/api/v1/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'
BASE='https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/master/'
with urllib.request.urlopen(API, timeout=60) as f:
    data=json.load(f)
files=[(x['name'], int(x['size']), x.get('sha256')) for x in data['Data']['ModelInfos']['safetensor']['files']]
# small auxiliary files not present on ModelScope
extra=['config.json','tokenizer.json','tokenizer_config.json']
for n in extra:
    files.append((n, -1, None))
print('files',len(files),flush=True)
q=queue.Queue()
for item in files: q.put(item)
lock=threading.Lock()
stop=False

def log(*a):
    with lock: print(*a,flush=True)

def download(name,size,sha):
    path=DEST/name
    part=DEST/(name+'.part')
    if path.exists() and (size<0 or path.stat().st_size==size):
        log('SKIP',name,path.stat().st_size); return
    part.parent.mkdir(parents=True,exist_ok=True)
    pos=part.stat().st_size if part.exists() else 0
    if size>=0 and pos>size:
        part.unlink(); pos=0
    url=(BASE if name not in extra else 'https://hf-mirror.com/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/main/')+urllib.parse.quote(name)
    attempt=0
    while True:
        try:
            headers={'User-Agent':'Mozilla/5.0'}
            if pos: headers['Range']=f'bytes={pos}-'
            req=urllib.request.Request(url,headers=headers)
            with urllib.request.urlopen(req,timeout=120) as resp:
                code=resp.status
                if pos and code!=206:
                    log('RESTART',name,'server returned',code); pos=0; part.unlink(missing_ok=True)
                    continue
                with open(part,'ab' if pos else 'wb') as out:
                    while True:
                        chunk=resp.read(8*1024*1024)
                        if not chunk: break
                        out.write(chunk); pos+=len(chunk)
            if size>=0 and pos!=size:
                log('SHORT',name,pos,size); attempt+=1; time.sleep(2); continue
            os.replace(part,path)
            log('DONE',name,path.stat().st_size)
            return
        except Exception as e:
            attempt+=1
            if attempt%5==0: log('RETRY',name,attempt,repr(e)[:160])
            time.sleep(min(30,2*attempt))

def worker():
    while True:
        try: item=q.get_nowait()
        except queue.Empty: return
        try: download(*item)
        except Exception as e: log('FAIL',item[0],repr(e))
        finally: q.task_done()

threads=[threading.Thread(target=worker,daemon=True) for _ in range(24)]
for t in threads: t.start()
for t in threads: t.join()
left=sum(1 for n,s,_ in files if not (DEST/n).exists() or (s>=0 and (DEST/n).stat().st_size!=s))
print('ALL_DONE' if not left else f'INCOMPLETE {left}',flush=True)
