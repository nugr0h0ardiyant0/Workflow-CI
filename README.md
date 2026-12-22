# Pelatihan ulang Wine Quality

P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis (2009). [Wine Quality](https://doi.org/10.24432/C56S3T), UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Subset merah, dengan duplikat dihapus, skor diubah menjadi label biner dan data dibagi secara terstratifikasi.

Data berasal dari [eksperimen](https://github.com/nugr0h0ardiyant0/Eksperimen_SML_Nugroho-Ardiyanto). Label positif menunjukkan skor minimal 6. Skrip membandingkan delapan kombinasi parameter Random Forest pada lima lipatan data latih, kemudian mengevaluasi model terpilih pada data uji.

Push ke main dan Run workflow memicu MLflow Project. CI memeriksa ulang kemampuan model memprediksi lima sampel dan menuntut akurasi uji di atas 60%. Unduh wine-model dari Actions untuk mendapatkan model MLflow, ID run, hasil pencarian, grafik dan laporan klasifikasi. Retensi artefak 90 hari. Jalankan ulang untuk membuat artefak baru.

Reproduksi lokal dengan Python 3.12.7 dari akar repositori dalam lingkungan virtual aktif.

    python -m pip install -r MLProject/requirements.txt
    mlflow run ./MLProject --env-manager local

Berkas MLProject mendefinisikan entry point main. conda.yaml menyediakan alternatif lingkungan Conda. Gunakan model dari sumber tepercaya saja karena pemuatan model sklearn melakukan deserialisasi.
