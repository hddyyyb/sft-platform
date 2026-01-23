strs =  ["eat", "tea", "tan", "ate", "nat", "bat"]
group = dict()
for s in strs:
    t = ''.join(sorted(s))
    print(s,t)