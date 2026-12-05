import time, requests
H = {"User-Agent": "fxsignal research"}
for sid in ["IR3TIB01GBM156N", "NOTAREALSERIESX", "LRHUTTTTJPM156S"]:
    for url in [f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}",
                f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=1999-01-01&coed=2023-12-31"]:
        t = time.time()
        try:
            r = requests.get(url, headers=H, timeout=40)
            print(f"PROBE {sid} {time.time()-t:5.1f}s HTTP {r.status_code} {len(r.content)}B {r.text[:60]!r}", flush=True)
        except Exception as e:
            print(f"PROBE {sid} {time.time()-t:5.1f}s {type(e).__name__}", flush=True)
