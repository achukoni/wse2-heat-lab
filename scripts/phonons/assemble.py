import json, sys
m=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
m['bands']=b; m['source']=sys.argv[3]
json.dump(m,open(sys.argv[4],'w'),separators=(',',':'))
