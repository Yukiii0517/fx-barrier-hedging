"""Build a standalone English study page from the tables in one experiment."""
from pathlib import Path
import csv,json,sys
out=Path(sys.argv[1])
keys=('shocks','valuation') if (out/'shocks.csv').is_file() else ('actions','summary','path') if (out/'actions.csv').is_file() else ('daily','clock','matched')
d={}
for k in keys:
    with (out/(k+'.csv')).open(encoding='utf-8-sig',newline='') as h:
        d[k]=list(csv.DictReader(h))
p=Path('view.txt').read_text(encoding='utf-8').replace('__DATA__',json.dumps(d,separators=(',',':')))
(out/'dashboard.html').write_text(p,encoding='utf-8')
