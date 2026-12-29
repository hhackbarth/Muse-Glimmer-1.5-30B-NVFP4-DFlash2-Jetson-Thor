#!/usr/bin/env python3
"""The README's numbers: bench.py [URL] [decode] [edit] [parallel] [prompt] [checks] [long]    Standard library only.

Temperature 0, reasoning_effort low. Decode = (completion tokens - 1) / (last - first streamed token), reasoning included.
Prompt = prompt tokens / time to first token, on text that starts with a new random word, so no cache can help.
One JSON line per request goes to results/bench.jsonl.
"""
import base64, concurrent.futures as cf, json, os, random, struct, sys, time, urllib.request, zlib
args = sys.argv[1:]; URL = args.pop(0).rstrip('/') if args and args[0].startswith('http') else 'http://127.0.0.1:8000/v1'
OUT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'bench.jsonl'), 'a', encoding='utf-8')
U = lambda s: [{'role': 'user', 'content': s}]

def ask(name, messages, max_tokens=600, **extra):
    body = dict(model='muse-glimmer-1.5-30b', messages=messages, max_tokens=max_tokens, temperature=0, reasoning_effort='low',
                stream=True, stream_options={'include_usage': True}, **extra)
    req = urllib.request.Request(URL + '/chat/completions', json.dumps(body).encode(), {
        'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ.get('VLLM_API_KEY', 'none')})
    t0 = time.perf_counter(); first = last = None; text = ''; calls = {}; usage = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            if not line.startswith(b'data:') or line[5:].strip() == b'[DONE]': continue
            d = json.loads(line[5:]); usage = d.get('usage') or usage
            for c in d.get('choices') or []:
                m = c['delta']; tc = m.get('tool_calls')
                if m.get('content') or m.get('reasoning_content') or m.get('reasoning') or tc: last = time.perf_counter(); first = first or last
                text += m.get('content') or ''
                for x in tc or []:
                    e = calls.setdefault(x['index'], ['', '']); f = x.get('function') or {}
                    e[0] += f.get('name') or ''; e[1] += f.get('arguments') or ''
    n, p = usage['completion_tokens'], usage['prompt_tokens']
    row = dict(name=name, prompt=p, tokens=n, ttft=round(first - t0, 3), decode=round((n - 1) / max(last - first, 1e-9), 1),
               total=round(time.perf_counter() - t0, 1))
    OUT.write(json.dumps(row) + '\n'); OUT.flush()
    return row | dict(text=text, calls=list(calls.values()), first=first, last=last)

ESSAY = 'Write an essay of about 450 words on why medieval cathedrals took so long to build.'
CODE = 'Write a Python module with an LRU cache class with TTL support, thread safety, type hints and unit tests.'
def decode():
    ask('warmup', U('Say hi.'), 20)
    for name, p in (('essay', ESSAY), ('code', CODE)):
        print(f'{name:<9}', ', '.join(f"{ask(name, U(p))['decode']} tok/s" for _ in range(3)), flush=True)

def edit():
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prepare_weights.py'), encoding='utf-8').read().strip()
    want = src.replace('mxfp8', 'decode_mxfp8')
    for _ in range(3):
        r = ask('edit', U('Rename the function mxfp8 to decode_mxfp8 everywhere in this file and change nothing else. Return the whole file '
                          f'in one code block and nothing else.\n\n~~~python\n{src}\n~~~'), 5000)
        print(f"edit      {r['decode']} tok/s, {r['tokens']} tokens, exact: {want in r['text']}", flush=True)

def parallel():
    ps = [CODE, ESSAY, 'Write a Rust function that parses an ISO 8601 date without crates, with tests.', 'Explain in 400 words how a heat pump works.']
    with cf.ThreadPoolExecutor(4) as ex: rs = list(ex.map(lambda p: ask('parallel', U(p)), ps))
    n = sum(r['tokens'] for r in rs); s = max(r['last'] for r in rs) - min(r['first'] for r in rs)
    print(f'4 at once {n / s:.0f} tok/s together', flush=True)

WORDS = ('the river carries old letters past a quiet harbour where nobody counts ships but every clerk writes long careful notes about grain '
         'winter roads copper bells and the price of salt in seven northern towns').split()
def prompt(sizes=((1900, 3), (13000, 2), (52000, 1))):
    ask('warmup', U(' '.join(WORDS * 60)), 5)
    for words, reps in sizes:
        for _ in range(reps):
            code = str(random.randrange(10**6, 10**7)); w = [random.choice(WORDS) for _ in range(words)]; at = int(words * .4)
            r = ask('prompt', U(f"Report {random.getrandbits(64):x}. {' '.join(w[:at])}. The archive code is {code}. {' '.join(w[at:])}.\n\n"
                                'What is the archive code? Answer with the number only.'), 300)
            print(f"prompt    {r['prompt']:>7} tokens: {r['prompt'] / r['ttft']:.0f} tok/s, first token after {r['ttft']} s, "
                  f"code found: {code in r['text']}", flush=True)
def long(): prompt(((290000, 1),))  # about 3 minutes at full load; watch the temperature

def png(w, h, px):
    raw = b''.join(b'\0' + b''.join(bytes(px(x, y)) for x in range(w)) for y in range(h))
    c = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    return b'\x89PNG\r\n\x1a\n' + c(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + c(b'IDAT', zlib.compress(raw)) + c(b'IEND', b'')
def shapes(x, y):
    if (x - 130) ** 2 + (y - 220) ** 2 < 8000: return 200, 20, 20
    return (20, 40, 200) if 260 < x < 400 and 150 < y < 290 else (245, 245, 245)
def checks():
    ok = lambda n, v, more='': print('PASS' if v else 'FAIL', n, more, flush=True)
    r = ask('math', U('What is 17 * 23? Answer with the number only.')); ok('arithmetic', '391' in r['text'], repr(r['text'][:40]))
    tool = [{'type': 'function', 'function': {'name': 'get_weather', 'parameters': {
        'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
    r = ask('tool', U('How warm is it in Hamburg right now?'), tools=tool)
    ok('tool call', bool(r['calls']) and json.loads(r['calls'][0][1]) == {'city': 'Hamburg'}, r['calls'])
    img = 'data:image/png;base64,' + base64.b64encode(png(448, 448, shapes)).decode()
    r = ask('image', [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': img}},
                                                   {'type': 'text', 'text': 'Name both shapes with their colours.'}]}])
    t = r['text'].lower(); ok('image', all(k in t for k in ('red', 'circle', 'blue', 'square')), repr(r['text'][:80]))
for s in args or ['decode', 'edit', 'parallel', 'prompt', 'checks']: globals()[s]()
