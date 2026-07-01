"""soseki_list.json の各作品を取得し、青空文庫記法を除去して1つに結合する。

前段: list_soseki.py で soseki_list.json を生成しておく。
出力: soseki_corpus.txt （UTF-8、結合済み本文）
"""
import json
import urllib.request
import zipfile
import io
import re
import time
import sys


def clean(text):
    """青空文庫テキスト（Shift_JIS由来）から本文だけを取り出す。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    # 先頭の題名・作者・凡例（------- で挟まれたブロック）を除去
    d = [i for i, l in enumerate(lines) if re.fullmatch(r"-{10,}", l.strip())]
    if len(d) >= 2:
        lines = lines[d[1] + 1:]
    body = "\n".join(lines)
    # 末尾の書誌情報（底本：...）を除去
    m = re.search(r"\n底本[：:]", body)
    if m:
        body = body[:m.start()]
    body = re.sub(r"※?［＃[^］]*］", "", body)  # 外字・注記
    body = re.sub(r"《[^》]*》", "", body)          # ルビ（読み）
    body = body.replace("｜", "")                   # ルビ起点記号
    body = re.sub(r"[ \t　]+\n", "\n", body)         # 行末空白
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip() + "\n"


def main():
    works = json.load(open("soseki_list.json", encoding="utf-8"))
    texts, ok, fail = [], 0, 0
    for i, w in enumerate(works):
        try:
            data = urllib.request.urlopen(w["url"], timeout=60).read()
            z = zipfile.ZipFile(io.BytesIO(data))
            tname = [n for n in z.namelist() if n.lower().endswith(".txt")][0]
            raw = z.read(tname)
            try:
                t = raw.decode("cp932")
            except Exception:
                t = raw.decode("shift_jis", errors="ignore")
            c = clean(t)
            if len(c) > 50:
                texts.append(c)
                ok += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
            print("FAIL", w["title"], repr(e)[:80], file=sys.stderr)
        time.sleep(0.25)  # 青空文庫サーバへの配慮
        if (i + 1) % 20 == 0:
            print("progress", i + 1, "/", len(works), flush=True)

    corpus = "\n\n".join(texts)
    with open("soseki_corpus.txt", "w", encoding="utf-8") as f:
        f.write(corpus)
    print("=== DONE ===")
    print(f"works ok: {ok} | fail: {fail}")
    print(f"total characters: {len(corpus):,}")
    print(f"unique characters (vocab size): {len(set(corpus))}")


if __name__ == "__main__":
    main()
