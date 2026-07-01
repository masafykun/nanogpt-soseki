"""青空文庫の全作品インデックスから、対象作家・新字新仮名のテキスト版を抽出する。

出力: soseki_list.json  ([{ "title": ..., "url": ... }, ...])
"""
import urllib.request
import zipfile
import io
import csv
import json

# 対象作家（姓, 名）。他作家に変える場合はここを変更（例: "太宰","治"）
SEI, MEI = "夏目", "漱石"

INDEX_URL = "https://www.aozora.gr.jp/index_pages/list_person_all_extended_utf8.zip"


def main():
    print("downloading index ...", flush=True)
    data = urllib.request.urlopen(INDEX_URL, timeout=120).read()
    z = zipfile.ZipFile(io.BytesIO(data))
    name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
    rows = list(csv.reader(z.read(name).decode("utf-8").splitlines()))

    header = rows[0]
    idx = {h: i for i, h in enumerate(header)}
    need = ["姓", "名", "作品名", "文字遣い種別", "テキストファイルURL"]
    missing = [k for k in need if k not in idx]
    if missing:
        raise SystemExit(f"missing columns: {missing}")
    i_sei, i_mei, i_title, i_kana, i_url = (idx[k] for k in need)

    author = [
        r for r in rows[1:]
        if len(r) > max(i_sei, i_mei, i_kana, i_url)
        and r[i_sei] == SEI and r[i_mei] == MEI
    ]
    shin = [
        r for r in author
        if r[i_kana] == "新字新仮名" and r[i_url].strip().endswith(".zip")
    ]
    out = [{"title": r[i_title], "url": r[i_url].strip()} for r in shin]

    with open("soseki_list.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"{SEI}{MEI}: {len(author)} works | 新字新仮名+txt: {len(shin)} "
          f"-> soseki_list.json")


if __name__ == "__main__":
    main()
