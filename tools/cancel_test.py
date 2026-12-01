"""Client disconnect in the middle of a streamed reply (stdlib only): the server must survive it and its next replies
must equal a fresh server's / the CLI's. With launch-ahead, the token after the cancelled one is already running when
the disconnect is noticed (Session completes it, Model::finish_ahead).

Usage: cancel_test.py base_url expected_text_file   (expected = CLI greedy reply to Q, 96 tokens)
"""
import json
import socket
import sys
import time
import urllib.parse
import urllib.request

BASE = sys.argv[1]
Q = "Explain what a mutex is in two sentences."


def post(body):
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


for _ in range(600):
    try:
        if urllib.request.urlopen(BASE + "/health", timeout=2).status == 200:
            break
    except Exception:
        time.sleep(1)

u = urllib.parse.urlparse(BASE)
ok = True
for n_chunks in (3, 12):
    # raw socket: read a few SSE chunks of a long reply, then close the connection
    body = json.dumps({"messages": [{"role": "user", "content": "Write a long story about a dragon and a lighthouse."}],
                       "max_tokens": 400, "stream": True}).encode()
    s = socket.create_connection((u.hostname, u.port))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
              + str(len(body)).encode() + b"\r\n\r\n" + body)
    got = b""
    while got.count(b"data: ") < n_chunks:
        got += s.recv(4096)
    s.close()
    time.sleep(0.5)
    r = post({"messages": [{"role": "user", "content": Q}], "max_tokens": 96})
    text = r["choices"][0]["message"]["content"]
    want = open(sys.argv[2]).read().strip()
    same = text.strip() == want
    ok &= same
    print(f"disconnect after {n_chunks} chunks -> next reply matches CLI: {same}  (reused {r['timings']['reused_tokens']})")
    if not same:
        print("  got: ", text[:200])
        print("  want:", want[:200])
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
