"""Mengambil subtitle bahasa Indonesia dari video kuliah YouTube untuk uji API.

Subtitle diambil dengan library youtube-transcript-api, yaitu teks yang sama
dengan menu "Tampilkan transkrip" di YouTube. Judul dan kanal diambil dari
endpoint oEmbed YouTube. Video tidak diunduh.

File transkrip diberi nama sesuai judul video, misalnya
transkrip/mudah-memahami-model-tcp-ip.txt. Nama file setiap video dicatat
di daftar_video.csv supaya bisa dibaca oleh uji_api.py.

Jalankan dari folder repo:
    pip install youtube-transcript-api httpx
    python uji_kuliah_asli/ambil_transkrip.py
"""
import csv
import os
import re
import time

import httpx
from youtube_transcript_api import YouTubeTranscriptApi

# kelompok: dalam domain = topik sains seperti data latih (AK Lectures),
#           luar domain  = topik teknologi yang tidak ada di data latih
daftar_video = [
    {'id_video': '-j5MHhrP-zc', 'bidang': 'Fisika', 'kelompok': 'dalam domain'},
    {'id_video': '4y_MCMl9PRI', 'bidang': 'Anatomi', 'kelompok': 'dalam domain'},
    {'id_video': '_8TdLyOXA0I', 'bidang': 'Fisiologi', 'kelompok': 'dalam domain'},
    {'id_video': 'Yhhp9yyz2tk', 'bidang': 'Kimia', 'kelompok': 'dalam domain'},
    {'id_video': 'X7bZcnzDEpc', 'bidang': 'Genetika', 'kelompok': 'dalam domain'},
    {'id_video': 'FXreNQbFw44', 'bidang': 'Algoritma dan Struktur Data', 'kelompok': 'luar domain'},
    {'id_video': '7iy1mac2FaU', 'bidang': 'Jaringan Komputer', 'kelompok': 'luar domain'},
    {'id_video': 'OVnNcpEJweE', 'bidang': 'Sistem Operasi', 'kelompok': 'luar domain'},
    {'id_video': '5HatpqfUEYc', 'bidang': 'Basis Data', 'kelompok': 'luar domain'},
    {'id_video': '1XtwFPCjF0M', 'bidang': 'Machine Learning', 'kelompok': 'luar domain'},
]

folder = os.path.dirname(os.path.abspath(__file__))
folder_transkrip = os.path.join(folder, 'transkrip')
os.makedirs(folder_transkrip, exist_ok=True)


def bersihkan(teks):
    # tag seperti [Musik] atau [Tepuk tangan] bukan ucapan dosen
    teks = re.sub(r'\[[^\]]*\]', ' ', teks)
    return re.sub(r'\s+', ' ', teks).strip()


def buat_nama_file(judul):
    # huruf kecil, selain huruf dan angka diganti '-', maksimal 80 karakter (aman untuk Windows)
    nama = re.sub(r'[^a-z0-9]+', '-', judul.lower()).strip('-')
    return nama[:80].rstrip('-') or 'tanpa-judul'


api = YouTubeTranscriptApi()
baris_csv = []
nama_terpakai = set()
for video in daftar_video:
    id_video = video['id_video']
    url = f'https://www.youtube.com/watch?v={id_video}'
    info = httpx.get('https://www.youtube.com/oembed', params={'url': url, 'format': 'json'}).json()

    subtitle = api.fetch(id_video, languages=['id'])
    teks = bersihkan(' '.join(potongan.text for potongan in subtitle))

    # kalau ada dua video berjudul sama, nama file kedua diberi akhiran ID video
    nama_file = buat_nama_file(info['title'])
    if nama_file in nama_terpakai:
        nama_file = f'{nama_file}-{id_video}'
    nama_terpakai.add(nama_file)
    nama_file = f'{nama_file}.txt'

    with open(os.path.join(folder_transkrip, nama_file), 'w', encoding='utf-8') as berkas:
        berkas.write(teks + '\n')

    baris_csv.append({**video, 'judul': info['title'], 'kanal': info['author_name'], 'url': url,
                      'nama_file': nama_file, 'subtitle_otomatis': subtitle.is_generated,
                      'jumlah_kata': len(teks.split())})
    print(f"{video['bidang']:<28} {len(teks.split()):>5} kata | {nama_file}")
    time.sleep(3)   # jeda supaya tidak diblokir YouTube

with open(os.path.join(folder, 'daftar_video.csv'), 'w', encoding='utf-8', newline='') as berkas:
    penulis = csv.DictWriter(berkas, fieldnames=list(baris_csv[0]))
    penulis.writeheader()
    penulis.writerows(baris_csv)
print('Tersimpan di', folder)
