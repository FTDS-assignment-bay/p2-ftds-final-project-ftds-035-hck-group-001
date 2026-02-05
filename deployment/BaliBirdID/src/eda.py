# ===================== IMPORT LIBRARY =====================
import streamlit as st
from pathlib import Path
from PIL import Image

# ===================== BASE DIR =====================
BASE_DIR = Path(__file__).resolve().parent

# ===================== MAIN APP =====================
def run():

    # ----- TITLE -----
    st.title("BaliBirdID: Bird in Bali Detector")

    # ----- HEADER IMAGE -----
    logo_path = BASE_DIR / "logo1.jpg"

    if logo_path.exists():
        st.image(Image.open(logo_path), use_container_width=True)
    else:
        st.error(f"Logo tidak ditemukan: {logo_path}")

    # ----- LATAR BELAKANG -----
    st.markdown("## Latar Belakang")

    st.markdown("""
                Bali adalah tempat wisata paling terkenal di Indonesia dan memiliki keanekaragaman hayati yang tinggi. 
                Sayangnya, kegiatan pariwisata bisa mengancam kelestarian alam. Salah satu cara untuk melihat apakah 
                alam Bali masih terjaga adalah dengan memantau dinamika populasi spesies yang sering teramati seperti 
                burung. Burung tidak hanya sebagai spesies yang berkontribusi dalam ekosistem natural, tetapi juga 
                suatu objek yang menarik untuk difoto.

                Biasanya, pemantauan burung dilakukan oleh dinas lingkungan hidup atau kelompok hobi pencinta alam. 
                Namun, wisatawan juga bisa dilibatkan untuk membantu mengamati burung-burung yang sering dijumpai 
                di Bali, sehingga kita bisa memperkirakan jumlah populasi mereka. Karena itu, proyek ini membuat aplikasi 
                berbasis computer vision yang memungkinkan wisatawan mengenali jenis burung dari foto yang mereka ambil. 
                Model ini hanya dapat mengklasifikasikan 10 burung, yang mana 5 di antaranya paling sering ditemukan di Bali 
                dan 5 lainnya burung yang rentan punah. Foto dan data dikurasi dari iNaturalist, sebuah web komunitas yang 
                bergerak di bidang pendataan observasi spesies di seluruh dunia. Jika foto tersebut teridentifikasi sebagai 
                salah satu dari spesies burung, maka foto dan metadata terkait akan dikirim ke lembaga terkait.

                Aplikasi ini memiliki dua tujuan: pertama, mengedukasi wisatawan tentang burung-burung di Bali; kedua, 
                mengumpulkan data tambahan untuk pendataan populasi burung di Bali. Proyek ini juga mendukung Sustainable 
                Development Goals Nomor 15, yaitu Life on Land.

    """)

# ===================== RUN APP =====================
if __name__ == "__main__":
    run()
