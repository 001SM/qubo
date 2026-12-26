import os

base = r'D:\玻色\合并退火'
results = []
for f in os.listdir(base):
    if not f.endswith('.py'):
        continue
    fp = os.path.join(base, f)
    try:
        for i, line in enumerate(open(fp, errors='ignore').readlines()):
            if '1000' in line and 'http' not in line and '#' not in line[:10]:
                results.append(f'{f}:{i+1}: {line.rstrip()}')
    except:
        pass

for r in results[:50]:
    print(r)
