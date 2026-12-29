"""Membuat modul contoh untuk demo. Butuh: pip install fpdf2. Teksnya ditulis sendiri untuk demo ini."""
from pathlib import Path

from fpdf import FPDF

ISI = [
    ("Bab 1. Sensor IMU", [
        "IMU (Inertial Measurement Unit) adalah sensor untuk memperkirakan gerak dan orientasi benda. IMU 6-axis berisi akselerometer 3 sumbu dan giroskop 3 sumbu. IMU 9-axis menambahkan magnetometer 3 sumbu.",
        "Akselerometer mengukur percepatan linear, termasuk gravitasi. Saat sensor diam, arah gravitasi bisa dipakai untuk menghitung roll dan pitch. Kelemahannya, hasil akselerometer mudah terganggu getaran.",
        "Giroskop mengukur kecepatan sudut. Sudut didapat dengan mengintegralkan kecepatan sudut terhadap waktu. Hasilnya halus dalam jangka pendek, tetapi bias kecil ikut terintegrasi sehingga sudut perlahan bergeser. Gejala ini disebut drift.",
    ]),
    ("Bab 2. Menggabungkan data sensor", [
        "Complementary filter menggabungkan giroskop yang stabil dalam jangka pendek dan akselerometer yang stabil dalam jangka panjang.",
        "Rumusnya: sudut = a x (sudut + gyro x dt) + (1 - a) x sudut_akselerometer. Pada contoh modul ini dipakai a = 0,98 dan dt = 0,01 detik.",
        "Nilai a yang lebih besar membuat hasil lebih percaya pada giroskop, sehingga lebih halus tetapi koreksi drift lebih lambat.",
    ]),
    ("Bab 3. Kendali PID", [
        "PID menghitung sinyal kendali dari error, yaitu selisih antara setpoint dan nilai terukur. Bagian proporsional (Kp) merespons error saat ini, bagian integral (Ki) menghilangkan error tetap, dan bagian derivatif (Kd) meredam perubahan cepat.",
        "Integral windup terjadi ketika aktuator sudah mencapai batasnya, tetapi error terus dijumlahkan. Akibatnya sistem mengalami overshoot besar dan lama kembali ke setpoint. Pencegahannya adalah membatasi nilai integral (clamping) atau menghentikan integrasi saat aktuator jenuh.",
        "Bagian derivatif sensitif terhadap noise, sehingga sinyal terukur biasanya difilter dulu sebelum diturunkan.",
    ]),
]

pdf = FPDF()
pdf.set_margins(22, 22)
for judul, paragraf in ISI:
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 10, judul, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 11)
    for p in paragraf:
        pdf.multi_cell(0, 6.5, p, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
pdf.output(str(Path(__file__).with_name("modul-sensor-dan-pid.pdf")))
