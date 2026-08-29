import json

chunks = json.load(open('../data/chunks.json'))
part14 = [c for c in chunks if c['source_file'] == 'part-14-parks-and-institutional-zones.pdf']
print(len(part14), 'chunks in part-14')
for c in part14:
    has_p2 = 'P2' in c['text']
    marker = '*** ' if has_p2 else '    '
    header = c['header']
    text_preview = c['text'][:100]
    print(marker + header + ' -> ' + text_preview)