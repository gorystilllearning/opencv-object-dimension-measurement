# Dokumentasi Teknis Pengukuran Dimensi Objek

Dokumen ini menjelaskan implementasi `object_size.py`: pengukuran panjang dan
lebar objek berbentuk kotak melalui webcam, menggunakan skala piksel per cm.

## 1. Alur Program

```text
Argumen terminal → buka kamera → ambil frame
→ grayscale → Gaussian blur → Otsu → penyesuaian polaritas
→ morphological closing → contour luar → filter bentuk kotak
→ koordinat kotak pembatas → panjang sisi dalam piksel
→ konversi ke cm → gambar hasil → baca keyboard → frame berikutnya
```

Program langsung menggunakan skala awal/manual `20 px/cm`, kecuali pengguna
memberikan `--scale`. **Nilai awal ini bukan hasil kalibrasi kamera.** Tombol
`k` menghitung skala baru dari benda referensi yang ukurannya diketahui.

## 2. Parameter Deteksi

| Konstanta | Nilai awal | Fungsi |
| --- | --- | --- |
| `WINDOW` | `Object Dimension Measurement` | Nama jendela hasil |
| `BLUR_KERNEL` | `(7, 7)` | Ukuran kernel Gaussian blur |
| `MORPH_KERNEL` | `(9, 9)` | Ukuran kernel closing |
| `MIN_CONTOUR_AREA` | `1500` | Luas contour minimum dalam piksel persegi |
| `MAX_FRAME_AREA_RATIO` | `0.85` | Batas luas contour dibanding luas frame |
| `APPROX_EPSILON_RATIO` | `0.035` | Toleransi penyederhanaan polygon terhadap keliling hull |
| `MIN_EXTENT` | `0.70` | Rasio minimum luas contour terhadap kotak pembatas |
| `MAX_ANGLE_COSINE` | `0.35` | Toleransi sudut polygon terhadap sudut siku-siku |
| `SCALE_STEP` | `0.5` | Perubahan skala manual setiap penekanan tombol +/- |

Nilai ini merupakan parameter implementasi, bukan hasil kalibrasi khusus
MacBook. Mengubah filter dapat memperbanyak atau mengurangi deteksi, tetapi
tidak otomatis memperbaiki akurasi ukuran.

## 3. Penjelasan Setiap Fungsi

### `is_rectangular(pts)`

**Masukan:** empat titik polygon dengan bentuk array `(4, 2)` atau `(4, 1, 2)`.
**Keluaran:** `True` atau `False`.

Fungsi memeriksa apakah keempat sudut mendekati 90°. Untuk setiap sudut,
dibentuk dua vektor menuju titik tetangganya, kemudian dihitung:

```text
cos(θ) = (v₁ · v₂) / (‖v₁‖ × ‖v₂‖)
```

Nilai absolut kosinus harus tidak melebihi `MAX_ANGLE_COSINE`. Pada sudut
90°, kosinusnya 0. Batas 0.35 memberi toleransi sekitar 69.5°–110.5°;
bukan pemeriksaan sudut tepat 90°.

Array tidak sesuai bentuk, koordinat NaN/inf, atau sisi bernilai nol ditolak.
Fungsi ini menyaring geometri, bukan mengenali identitas benda.

### `positive_number(value)`

**Masukan:** nilai argumen terminal, umumnya berupa teks.
**Keluaran:** angka `float` yang positif dan finite.

Dipakai oleh `argparse` untuk `--scale`, `--ref`, dan `--width`. Nilai nol,
negatif, NaN, atau inf menghasilkan kesalahan argumen. Teks bukan angka juga
ditolak oleh parser saat konversi `float` gagal.

### `parse_args(argv=None)`

**Masukan:** daftar argumen opsional; jika `None`, membaca argumen terminal.
**Keluaran:** pasangan `(parser, args)`.

| Argumen | Arti | Nilai awal |
| --- | --- | --- |
| `-s`, `--scale` | Skala awal/manual dalam px/cm | `20.0` |
| `-r`, `--ref`, `--reference-length` | Sisi terpanjang referensi dalam cm | `8.5` |
| `-w`, `--width` | Opsi lama untuk ukuran referensi | Tidak diisi |
| `-c`, `--camera` | Indeks kamera | `0` |

Jika `--width` diberikan, nilainya menggantikan `--ref`, terlepas dari urutan
kedua opsi tersebut. Indeks kamera negatif ditolak. Argumen tidak valid
menghasilkan exit code 2 sebelum kamera dibuka.

Contoh untuk referensi yang sisi terpanjangnya benar-benar 10 cm:

```sh
python object_size.py --ref 10
```

Perintah ini menyiapkan ukuran referensi; skala baru dihitung setelah `k`
ditekan. Program tidak mengukur jarak kamera dari nilai `--ref`.

### `box_sides(box)`

**Masukan:** array `(4, 2)` berisi sudut berurutan dari `cv2.boxPoints()`.
**Keluaran:** dua panjang sisi dalam piksel, diurutkan dari besar ke kecil.

Jarak dua titik dihitung menggunakan jarak Euclidean:

```text
jarak = √((x₂ − x₁)² + (y₂ − y₁)²)
```

Misalnya titik A `(100, 100)` dan B `(260, 220)`:

```text
jarak = √(160² + 120²) = 200 piksel
```

Di kode, `np.linalg.norm(box[1] - box[0])` menghitung sisi pertama, sedangkan
`np.linalg.norm(box[2] - box[1])` menghitung sisi yang bersebelahan. Koordinat
dipertahankan sebagai pecahan selama pengukuran. Array tidak valid atau
panjang sisi nol menghasilkan `ValueError`.

Ini menghitung **jarak antarsudut**, bukan menjumlahkan semua piksel putih
atau menghitung luas benda.

### `detect_boxes(frame)`

**Masukan:** frame berwarna dalam format BGR dari OpenCV.
**Keluaran:** daftar objek terdeteksi, diurutkan berdasarkan posisi X pusat.

Tahap pengolahan:

1. `cvtColor`: mengubah BGR menjadi grayscale.
2. `GaussianBlur`: menghaluskan citra agar noise berkurang.
3. Otsu: memilih ambang intensitas dari histogram dan menghasilkan binary.
4. Jika rata-rata binary di atas 127, polaritas dibalik. Heuristik ini
   mengasumsikan background mendominasi gambar.
5. Closing dua iterasi: membantu menutup celah pada mask.
6. `findContours(..., RETR_EXTERNAL, ...)`: mengambil contour paling luar.
7. Contour di bawah luas minimum atau di atas 85% luas frame dibuang.
8. `convexHull` dan `approxPolyDP`: membentuk hull dan menyederhanakannya.
9. Polygon harus memiliki empat sudut, convex, dan lolos `is_rectangular()`.
10. `minAreaRect`: membuat kotak pembatas berorientasi. Sisi nol dan extent
    di bawah batas ditolak. Extent adalah luas contour dibagi luas kotak.

Struktur setiap hasil:

```text
box  : empat sudut kotak pembatas, masih berupa pecahan piksel
cx   : koordinat X pusat kotak
area : luas contour asal dalam piksel persegi
```

Urutan kiri-ke-kanan hanya untuk penyajian. Referensi kalibrasi dipilih
berdasarkan **luas terbesar**, bukan posisi paling kiri.

### `calibrate_scale(boxes, reference_length_cm)`

**Masukan:** daftar deteksi dan sisi terpanjang referensi dalam cm.
**Keluaran:** skala dalam piksel per cm.

Fungsi memilih deteksi dengan `area` terbesar, mengambil sisi terpanjangnya
melalui `box_sides()`, lalu menghitung:

```text
skala = panjang referensi dalam piksel / panjang referensi dalam cm
```

Contoh: referensi 10 cm terdeteksi sepanjang 400 piksel:

```text
skala = 400 / 10 = 40 px/cm
```

**Pastikan kotak terbesar yang terdeteksi adalah referensi.** Saat kalibrasi,
paling aman letakkan referensi saja dulu. Program tidak mengetahui sendiri
apakah benda terbesar itu referensi yang benar.

Ukuran referensi yang tidak valid atau daftar deteksi kosong menghasilkan
`ValueError`. Pada loop utama, kalibrasi gagal menampilkan pesan dan tidak
mengganti skala sebelumnya. Kalibrasi berhasil berlaku pada frame berikutnya.

### `draw_frame(frame, boxes, scale, status)`

**Masukan:** frame, deteksi, skala positif, dan teks status.
**Keluaran:** salinan frame dengan anotasi; gambar masukan tidak diubah.

Untuk setiap kotak, fungsi menggambar batas dan titik sudut, lalu menghitung:

```text
Panjang (cm) = sisi terpanjang dalam piksel / skala
Lebar (cm)   = sisi terpendek dalam piksel / skala
```

Dengan skala 40 px/cm dan kotak 320 × 160 piksel, hasilnya 8 × 4 cm.
Label `P` menampilkan panjang, label `L` menampilkan lebar. Ukuran cm
ditampilkan satu desimal; informasi piksel pada label dibulatkan ke integer
untuk tampilan saja.

Fungsi juga menampilkan jumlah kotak, skala aktif, kontrol keyboard, status
kalibrasi/manual, dan identitas kelompok. Fungsi ini tidak membaca kamera
atau keyboard; itu tanggung jawab `main()`.

### `main(argv=None)`

**Masukan:** argumen terminal opsional.
**Keluaran:** exit code; 0 untuk keluar normal, 1 jika pembacaan frame gagal.

Fungsi mengatur parser, pembukaan kamera, pemrosesan frame, dan keyboard.
Kamera gagal dibuka menghasilkan kesalahan parser dengan exit code 2.

| Tombol | Perilaku |
| --- | --- |
| `k` / `K` | Kalibrasi dari kotak terbesar pada frame saat itu |
| `+` / `=` | Menambah skala 0.5 px/cm |
| `-` / `_` | Mengurangi skala 0.5 px/cm jika hasilnya tetap positif |
| `q` / `Q` / Esc | Keluar normal |

Skala disimpan sepanjang loop, bukan dihitung ulang di setiap frame.
Pengaturan +/- mengubah status menjadi manual. Semakin besar skalanya,
semakin kecil hasil ukuran cm untuk jumlah piksel yang sama.

Blok `finally` melepas kamera dan menutup jendela, termasuk ketika terjadi
exception. Penjaga `if __name__ == "__main__"` membuat impor modul tidak
langsung membuka kamera.

## 4. Kalibrasi dan Evaluasi Selisih Ukuran

1. Ukur referensi memakai penggaris, lalu masukkan sisi terpanjangnya lewat
   `--ref`. Nilai contoh bukan ukuran otomatis benda pengguna.
2. Kamera harus hampir tegak lurus ke meja; gunakan background polos dan kontras.
3. Letakkan referensi saja, pastikan contour mengikuti batas bendanya, lalu tekan k.
4. Uji beberapa benda lain pada bidang yang sama, misalnya 5, 10, dan 15 cm.
   Catat hasil program dan hasil penggaris untuk panjang maupun lebar.
5. Setelah kamera, jarak, zoom, resolusi, atau bidang berubah, kalibrasi ulang.
   Versi ini tidak mendeteksi semua perubahan tersebut secara otomatis.

Jika selisihnya proporsional dan contour sudah benar, koreksi skala dapat
dihitung dengan:

```text
skala baru = skala lama × hasil program / ukuran sebenarnya
```

Contoh: skala 20 px/cm menghasilkan pembacaan 6 cm untuk benda 5 cm:

```text
skala baru = 20 × 6 / 5 = 24 px/cm
```

Nilai itu dapat diberikan melalui `--scale 24` atau disesuaikan dengan +/-.
Periksa kembali pada benda lain. Jangan langsung mengurangi semua hasil
dengan 1 cm: koreksi offset tidak sama dengan koreksi skala.

## 5. Batasan

- Selisih 1 cm bukan batas tetap OpenCV, tetapi penyebabnya belum tentu skala.
  Contour, bayangan, perspektif, dan distorsi lensa dapat ikut memengaruhi hasil.
- Objek di atas 85% luas frame dibuang oleh filter. Objek yang mendominasi
  gambar juga dapat membalik keputusan polaritas binary secara keliru.
- Benda besar perlu terlihat utuh dengan margin background. Memundurkan kamera
  mengubah skala, sehingga perlu kalibrasi ulang.
- Referensi dan benda harus berada pada bidang/ketinggian yang sama. Rotasi
  di bidang meja berbeda dari kemiringan ke arah kamera.
- Convex hull dan closing dapat menyatukan bagian berdekatan. Bentuk menyerupai
  kotak pada background masih dapat diterima sebagai objek.
- Menampilkan satu desimal bukan bukti ketelitian 0.1 cm. Kalibrasi ini bukan
  kalibrasi intrinsik kamera atau pengukuran 3D.

## 6. Pengujian dan Referensi

Jalankan `python -m unittest discover -v`. Tes di `test_object_size.py`
mencakup nilai ukuran sintetis, rotasi, kalibrasi kotak terbesar, skala tetap,
kontrol manual, background terang/gelap, validasi input, dan cleanup kamera.
Kamera dan GUI disimulasikan; kelulusan tes tidak membuktikan akurasi fisik.

Asal adaptasi dan kredit penulis tercantum di [AUTHORS.md](AUTHORS.md).
Panduan instalasi dan menjalankan aplikasi ada di [README.md](README.md).
