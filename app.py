import os
import json
import tempfile
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from pydantic import BaseModel, Field
from typing import List, Literal
from google import genai
from google.genai import types

# ==========================================
# 1. إعدادات الصفحة
# ==========================================
st.set_page_config(
    page_title="Farmakognozi Test Simülatörü",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Farmakognozi AI Test Simülatörü")
st.markdown(
    "Birden fazla büyük PDF ders notunu yükleyin, zorluk seviyesini ve soru odağını seçin; "
    "isteğe bağlı olarak güvenilir farmakognozi kaynaklarıyla desteklenmiş **Türkçe MCQ** sınavları oluşturun."
)

# ==========================================
# 2. هيكلة البيانات (Pydantic Schema)
# ==========================================
class SourceInfo(BaseModel):
    title: str = Field(description="Kaynak adı veya referans")
    url: str = Field(description="Varsa güvenilir bağlantı, yoksa boş bırakın")

class QuestionItem(BaseModel):
    id: int
    difficulty: Literal["Kolay", "Orta", "Zor"]
    question_focus: str = Field(description="Soru odağı: Familya Tespiti, Kimyasal Dönüşüm, Etken Madde veya Genel")
    question: str = Field(description="Soru metni (Türkçe, Latince drog/bitki adları italik olabilir)")
    options: List[str] = Field(description="Tam olarak 4 veya 5 şıklı seçenekler (A, B, C, D...)")
    correct_answer_index: int = Field(description="Doğru şıkkın 0'dan başlayan indeksi")
    explanation: str = Field(description="Detaylı akademik açıklama (familya, drog adı, etken madde, biyosentez/dönüşüm veya teşhis testi)")
    topic: str = Field(description="Alt konu (örn: Alkaloitler, Glikozitler, Uçucu Yağlar, Tanenler)")
    sources: List[SourceInfo] = Field(default_factory=list, description="Kullanılan kaynaklar")

class QuizResponse(BaseModel):
    questions: List[QuestionItem]

# ==========================================
# 3. الشريط الجانبي (İstemci & Ayarlar)
# ==========================================
with st.sidebar:
    st.header("⚙️ Sınav Ayarları")

    api_key = st.text_input(
        "Gemini API Anahtarı",
        type="password",
        value=os.environ.get("GEMINI_API_KEY", ""),
        help="Google AI Studio'dan aldığınız API anahtarını girin."
    )

    model_presets = [
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "Özel Model Adı (Manuel)"
    ]
    selected_preset = st.selectbox(
        "Yapay Zeka Modeli",
        model_presets,
        index=0,
        help="404 hatası alırsanız buradan modeli değiştirin veya manuel girin."
    )

    if selected_preset == "Özel Model Adı (Manuel)":
        model_name = st.text_input(
            "Model Kimliği",
            value="gemini-3.5-flash-lite",
            help="Örn: gemini-3.5-flash-lite"
        ).strip()
    else:
        model_name = selected_preset

    auto_fallback = st.checkbox(
        "404 durumunda yedek modele geç",
        value=True,
        help="Seçili model bulunamazsa listedeki diğer modelleri otomatik dener."
    )

    st.divider()

    difficulty_choice = st.selectbox(
        "Zorluk Seviyesi",
        ["Karışık", "Kolay", "Orta", "Zor"],
        index=0
    )

    focus_choice = st.selectbox(
        "Soru Odağı (Özel Modlar)",
        [
            "Karma (Tüm Konular)",
            "Bitki Familyası & Drog Tanıma",
            "Kimyasal Dönüşümler & Biyosentez",
            "Etken Maddeler & Teşhis Reaksiyonları"
        ],
        index=0
    )

    num_questions = st.slider("Soru Sayısı", min_value=5, max_value=40, value=10, step=5)
    num_options = st.radio("Şık Sayısı", [4, 5], index=1, horizontal=True)

    st.divider()
    st.subheader("📚 Güvenilir Kaynak Desteği")
    use_external_sources = st.toggle(
        "Güvenilir Farmakognozi Kaynaklarını Kullan",
        value=True,
        help="Açık olduğunda yapay zeka yüklediğiniz PDF'lere ek olarak seçili akademik kaynakları referans alır."
    )

    trusted_sources_list = [
        "Trease and Evans' Pharmacognosy",
        "European Pharmacopoeia (Ph. Eur.)",
        "Türk Farmakopesi (TF)",
        "EMA Herbal Monographs (HMPC)",
        "WHO Monographs on Selected Medicinal Plants",
        "PubMed / NCBI & PubChem"
    ]

    selected_sources = []
    if use_external_sources:
        selected_sources = st.multiselect(
            "Bağlanılacak Kaynaklar",
            trusted_sources_list,
            default=[
                "Trease and Evans' Pharmacognosy",
                "European Pharmacopoeia (Ph. Eur.)",
                "EMA Herbal Monographs (HMPC)"
            ]
        )
    else:
        st.info("Sorular yalnızca yüklediğiniz PDF dosyalarından üretilecektir.")

# ==========================================
# 4. دالة استخراج النص من PDF متعددة
# ==========================================
def extract_text_from_pdfs(uploaded_files) -> str:
    combined_text = []
    for file in uploaded_files:
        try:
            reader = PdfReader(file)
            file_text = []
            for page in reader.pages:
                txt = page.extract_text()
                if txt:
                    file_text.append(txt)
            full_text = "\n".join(file_text).strip()
            if full_text:
                combined_text.append(f"\n--- DOSYA: {file.name} ---\n{full_text}")
            else:
                st.warning(
                    f"⚠️ '{file.name}' dosyasından metin okunamadı (taranmış/görsel PDF olabilir). "
                    "Büyük taranmış dosyalar için 'Doğrudan Gemini Dosya Analizi' modunu kullanın."
                )
        except Exception as e:
            st.error(f"'{file.name}' okunurken hata oluştu: {e}")
    return "\n".join(combined_text)

# ==========================================
# 5. واجهة رفع الملفات وتوليد الأسئلة
# ==========================================
uploaded_files = st.file_uploader(
    "📂 Farmakognozi PDF Dosyalarını Yükleyin (Birden fazla seçebilirsiniz - Maks 100 MB/dosya)",
    type=["pdf"],
    accept_multiple_files=True
)

processing_mode = st.radio(
    "Büyük/Taranmış Dosya İşleme Yöntemi",
    [
        "Hızlı Metin Okuma (Metin tabanlı PDF'ler)",
        "Doğrudan Gemini Dosya Analizi (Taranmış CamScanner/Görsel PDF'ler)"
    ],
    index=0,
    help="Notlarınız fotoğraf/tarama ise ikinci seçeneği kullanın."
)

if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None
if "user_answers" not in st.session_state:
    st.session_state.user_answers = {}
if "submitted" not in st.session_state:
    st.session_state.submitted = False

def build_focus_instruction(focus: str) -> str:
    if focus == "Bitki Familyası & Drog Tanıma":
        return (
            "Odak: Soruların ağırlıklı kısmı bitki familyası (ör. Solanaceae, Papaveraceae, Lamiaceae, Apiaceae), "
            "Latince binominal ad, kullanılan drog kısmı ve morfolojik ayırt edici özellikler üzerine olsun."
        )
    if focus == "Kimyasal Dönüşümler & Biyosentez":
        return (
            "Odak: Soruların ağırlıklı kısmı biyosentetik yolaklar (shikimat, mevalonat, MEP), "
            "prekürsör -> ara ürün -> aktif bileşik dönüşümleri, hidroliz/oksidasyon/esterifikasyon reaksiyonları ve "
            "yapı-aktivite ilişkileri üzerine olsun."
        )
    if focus == "Etken Maddeler & Teşhis Reaksiyonları":
        return (
            "Odak: Soruların ağırlıklı kısmı alkaloit, glikozit, flavonoit, tanen, saponin ve uçucu yağ sınıfları, "
            "Dragendorff/Mayer/Liebermann-Burchard/Borntrager gibi teşhis testleri ve farmakolojik etkiler üzerine olsun."
        )
    return (
        "Odak: Bitki familyası tespiti, kimyasal dönüşümler/biyosentez, etken madde sınıfları ve teşhis "
        "reaksiyonları arasında dengeli bir dağılım sağla."
    )

def get_candidate_models(primary_model: str, allow_fallback: bool) -> List[str]:
    candidates = []
    if primary_model:
        candidates.append(primary_model.replace("models/", ""))
    if allow_fallback:
        for fallback in ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"]:
            if fallback not in candidates:
                candidates.append(fallback)
    return candidates

def generate_quiz():
    if not api_key:
        st.error("Lütfen sol menüden Gemini API anahtarınızı girin.")
        return
    if not uploaded_files:
        st.error("Lütfen en az bir PDF dosyası yükleyin.")
        return
    if not model_name:
        st.error("Lütfen geçerli bir model adı girin.")
        return

    client = genai.Client(api_key=api_key)

    if use_external_sources and selected_sources:
        source_instruction = (
            f"Ayrıca aşağıdaki güvenilir farmakognozi kaynaklarındaki güncel akademik bilgileri referans al ve "
            f"doğruluğu teyit et: {', '.join(selected_sources)}. Her sorunun 'sources' alanında "
            f"yararlandığın kaynak adını belirt."
        )
    else:
        source_instruction = (
            "Soruları YALNIZCA yüklenen ders notlarına dayanarak oluştur. "
            "Dış kaynak ekleme, 'sources' alanını yüklenen dosya adıyla doldur."
        )

    difficulty_instruction = (
        "Soruların zorluğunu Kolay (%30), Orta (%40) ve Zor (%30) olacak şekilde dengeli dağıt."
        if difficulty_choice == "Karışık"
        else f"Tüm sorular '{difficulty_choice}' zorluk seviyesinde olmalıdır."
    )

    focus_instruction = build_focus_instruction(focus_choice)

    system_prompt = f"""
    Sen Eczacılık Fakültesi Farmakognozi (علم العقاقير) anabilim dalında uzman bir profesörsün.
    Verilen ders notlarına dayanarak {num_questions} adet çoktan seçmeli (MCQ) soru hazırla.

    Kurallar:
    1. Tüm sorular, şıklar ve açıklamalar akıcı ve akademik Türkçe olmalıdır.
    2. Her soruda tam olarak {num_options} seçenek bulunmalıdır.
    3. {difficulty_instruction}
    4. {focus_instruction}
    5. {source_instruction}
    6. Açıklamalarda ilgili familyayı, kimyasal dönüşüm adımını veya teşhis testini net biçimde özetle.
    7. Çıktıyı kesinlikle istenen JSON şemasında ver.
    """

    temp_paths = []
    uploaded_gemini_files = []

    with st.spinner("📚 Dosyalar analiz ediliyor ve sorular oluşturuluyor... (Büyük dosyalarda 15-45 saniye sürebilir)"):
        try:
            contents = []

            if "Hızlı Metin" in processing_mode:
                extracted_text = extract_text_from_pdfs(uploaded_files)
                if not extracted_text.strip():
                    st.error(
                        "Dosyalardan metin çıkarılamadı. Lütfen 'Doğrudan Gemini Dosya Analizi' seçeneğini deneyin."
                    )
                    return
                contents.append(extracted_text[:450000])
                contents.append(system_prompt)
            else:
                for uf in uploaded_files:
                    suffix = os.path.splitext(uf.name)[1] or ".pdf"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uf.getbuffer())
                        temp_paths.append(tmp.name)

                    g_file = client.files.upload(file=temp_paths[-1])
                    uploaded_gemini_files.append(g_file)
                    contents.append(g_file)
                contents.append(system_prompt)

            config = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=QuizResponse,
                temperature=0.3
            )

            candidates = get_candidate_models(model_name, auto_fallback)
            response = None
            used_model = None
            last_error = None

            for candidate in candidates:
                try:
                    response = client.models.generate_content(
                        model=candidate,
                        contents=contents,
                        config=config
                    )
                    used_model = candidate
                    break
                except Exception as model_err:
                    last_error = model_err
                    err_text = str(model_err)
                    if "404" in err_text or "NOT_FOUND" in err_text:
                        continue
                    raise

            if response is None:
                raise RuntimeError(f"Uygun model bulunamadı. Son hata: {last_error}")

            data = json.loads(response.text)
            st.session_state.quiz_data = data["questions"]
            st.session_state.user_answers = {}
            st.session_state.submitted = False
            st.success(
                f"✅ {len(st.session_state.quiz_data)} adet Farmakognozi sorusu başarıyla oluşturuldu! "
                f"(Model: `{used_model}`)"
            )

        except Exception as e:
            st.error(f"Soru üretimi sırasında bir hata oluştu: {e}")
        finally:
            for tp in temp_paths:
                if os.path.exists(tp):
                    try:
                        os.remove(tp)
                    except OSError:
                        pass
            for gf in uploaded_gemini_files:
                try:
                    client.files.delete(name=gf.name)
                except Exception:
                    pass

if st.button("🚀 Sınavı Oluştur", type="primary", use_container_width=True):
    generate_quiz()

# ==========================================
# 6. عرض الاختبار والنتائج
# ==========================================
if st.session_state.quiz_data:
    st.divider()
    st.subheader("📝 Oluşturulan Sınav")

    letters = ["A", "B", "C", "D", "E"]

    for idx, q in enumerate(st.session_state.quiz_data):
        q_num = idx + 1
        diff_badge = {
            "Kolay": "🟢 Kolay",
            "Orta": "🟡 Orta",
            "Zor": "🔴 Zor"
        }.get(q["difficulty"], q["difficulty"])

        with st.container(border=True):
            st.markdown(
                f"**Soru {q_num}** &nbsp;|&nbsp; `{diff_badge}` &nbsp;|&nbsp; "
                f"`{q.get('question_focus', 'Genel')}` &nbsp;|&nbsp; *{q.get('topic', 'Genel Farmakognozi')}*"
            )
            st.markdown(q["question"])

            formatted_options = [f"{letters[i]}) {opt}" for i, opt in enumerate(q["options"])]
            choice = st.radio(
                f"Cevabınız (Soru {q_num})",
                formatted_options,
                index=None,
                key=f"q_{idx}",
                disabled=st.session_state.submitted,
                label_visibility="collapsed"
            )
            if choice is not None:
                st.session_state.user_answers[idx] = formatted_options.index(choice)

            if st.session_state.submitted:
                user_ans = st.session_state.user_answers.get(idx, None)
                correct_idx = q["correct_answer_index"]
                if user_ans == correct_idx:
                    st.success(f"✅ Doğru! Cevap: **{letters[correct_idx]}**")
                else:
                    user_str = letters[user_ans] if user_ans is not None else "Boş"
                    st.error(
                        f"❌ Yanlış! (Sizin cevabınız: **{user_str}** | Doğru cevap: **{letters[correct_idx]}**)"
                    )

                with st.expander("💡 Açıklama ve Kaynaklar", expanded=True):
                    st.write(q["explanation"])
                    if q.get("sources"):
                        st.markdown("**Kaynaklar:**")
                        for src in q["sources"]:
                            if src.get("url"):
                                st.markdown(f"- [{src['title']}]({src['url']})")
                            else:
                                st.markdown(f"- {src['title']}")

    if not st.session_state.submitted:
        if st.button("✅ Sınavı Bitir ve Değerlendir", type="primary", use_container_width=True):
            st.session_state.submitted = True
            st.rerun()
    else:
        st.divider()
        st.subheader("📊 Sınav Performans Özeti")

        rows = []
        correct_total = 0
        for idx, q in enumerate(st.session_state.quiz_data):
            is_correct = st.session_state.user_answers.get(idx) == q["correct_answer_index"]
            if is_correct:
                correct_total += 1
            rows.append({
                "Soru": f"S{idx+1}",
                "Odak": q.get("question_focus", "Genel"),
                "Konu": q.get("topic", "Genel"),
                "Zorluk": q["difficulty"],
                "Durum": "Doğru" if is_correct else "Yanlış / Boş"
            })

        df_results = pd.DataFrame(rows)
        score = (correct_total / len(st.session_state.quiz_data)) * 100

        col1, col2, col3 = st.columns(3)
        col1.metric("Toplam Doğru", f"{correct_total} / {len(st.session_state.quiz_data)}")
        col2.metric("Başarı Oranı", f"%{score:.1f}")
        col3.metric("Kaynak Modu", "Dış Kaynak + PDF" if use_external_sources else "Sadece PDF")

        st.markdown("#### Zorluk Seviyesine Göre Dağılım")
        summary_df = df_results.groupby("Zorluk")["Durum"].value_counts().unstack(fill_value=0)
        st.dataframe(summary_df, use_container_width=True)

        csv_data = df_results.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 Sonuçları CSV Olarak İndir",
            data=csv_data,
            file_name="farmakognozi_sonuc.csv",
            mime="text/csv"
        )