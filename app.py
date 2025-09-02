# app.py – Painel Weni (refatorado: navegação por categorias + Sentimentos BI)
import re
from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import pydeck as pdk
import json
import math


# -------- Arquivos esperados --------
ARQ_CONTACTS = Path("arquivos_clientes_por_contact.csv")
ARQ_LOGS     = Path("tabela_orderforms_enriquecida.csv")

# Sentimento (já GERADOS por script externo; aqui só BI/visualização)
PER_MESSAGE_CSV = Path("sentimentos_per_message.csv")
OVERALL_CSV     = Path("sentimentos_overall_por_contato.csv")

st.set_page_config(page_title="Painel Weni • Logs e Mídias", layout="wide")

# ===== Navegação por categorias (lateral) =====
st.sidebar.title("📂 Navegação")
nav = st.sidebar.radio(
    "Escolha uma categoria",
    [
        "📊 KPIs & Mapa",
        "🖼️ Imagens",
        "🎧 Áudios",
        "📄 PDFs",
        "📊 Excel",
        "📝 Docs",
        "📦 Outros",
        "💬 Sentimentos (BI)"
    ],
    index=0
)

# ==== Utils ====
def parse_money(x: str) -> float:
    if pd.isna(x): return 0.0
    s = str(x).strip()
    if s == "" or s.upper() in {"N/A", "#N/A"}: return 0.0
    s = re.sub(r"[^0-9,\.]", "", s)
    if "," in s and s.count(",") == 1 and s.count(".") <= 1:
        s = s.replace(".", "").replace(",", ".")
    try:
        return float(s)
    except Exception:
        return 0.0

CEP_REGEX = re.compile(r"^(\d{5})-?(\d{3})$")

def normalize_cep(cep):
    if not isinstance(cep, str): cep = str(cep) if cep is not None else ""
    cep = cep.strip()
    m = CEP_REGEX.match(cep)
    return f"{m.group(1)}-{m.group(2)}" if m else ""

def cep_to_uf(cep):
    cep_norm = normalize_cep(cep)
    if not cep_norm: return ""
    base = int(cep_norm[:5])
    ranges = [
        (1000, 19999, "SP"),
        (20000, 28999, "RJ"),
        (29000, 29999, "ES"),
        (30000, 39999, "MG"),
        (40000, 48999, "BA"),
        (49000, 49999, "SE"),
        (50000, 56999, "PE"),
        (57000, 57999, "AL"),
        (58000, 58999, "PB"),
        (59000, 59999, "RN"),
        (60000, 63999, "CE"),
        (64000, 64999, "PI"),
        (65000, 65999, "MA"),
        (66000, 68899, "PA"),
        (68900, 68999, "AP"),
        (69000, 69299, "AM"),
        (69300, 69399, "RR"),
        (69400, 69899, "AM"),
        (69900, 69999, "AC"),
        (70000, 72799, "DF"),
        (72800, 76799, "GO"),
        (76800, 76999, "RO"),
        (77000, 77999, "TO"),
        (78000, 78899, "MT"),
        (79000, 79999, "MS"),
        (80000, 87999, "PR"),
        (88000, 89999, "SC"),
        (90000, 99999, "RS"),
    ]
    for a, b, uf in ranges:
        if a <= base <= b:
            return uf
    return ""

UF_CENTROIDS = {
    "AC": (-9.0238, -70.8120), "AL": (-9.5700, -36.7820), "AP": (0.0349, -51.0694),
    "AM": (-3.1189, -60.0217), "BA": (-12.9718, -38.5011), "CE": (-3.7169, -38.5423),
    "DF": (-15.7939, -47.8828), "ES": (-20.2976, -40.2958), "GO": (-16.6869, -49.2648),
    "MA": (-2.5391, -44.2825), "MG": (-19.9167, -43.9345), "MS": (-20.4697, -54.6201),
    "MT": (-15.6010, -56.0974), "PA": (-1.4558, -48.5039), "PB": (-7.1195, -34.8450),
    "PE": (-8.0476, -34.8770), "PI": (-5.0892, -42.8016), "PR": (-25.4284, -49.2733),
    "RJ": (-22.9068, -43.1729), "RN": (-5.7945, -35.2110), "RO": (-8.7619, -63.9039),
    "RR": (2.8235, -60.6758), "RS": (-30.0346, -51.2177), "SC": (-27.5945, -48.5480),
    "SE": (-10.9472, -37.0731), "SP": (-23.5505, -46.6333), "TO": (-10.1840, -48.3336),
}

def split_links(cell):
    if pd.isna(cell) or str(cell).strip() == "": return []
    return [u.strip() for u in str(cell).split(";") if u.strip()]

def count_links(series):
    return sum(len(split_links(x)) for x in series.fillna(""))

def _filename_from_url(u: str) -> str:
    try:
        name = u.split("?")[0].rstrip("/").split("/")[-1]
        return name or u
    except Exception:
        return u

# ==== Load base (contacts & logs) ====
@st.cache_data(show_spinner=False)
@st.cache_data(show_spinner=False)
def load_contacts_and_logs(contacts_path: Path, logs_path: Path):
    # contatos agora em CSV
    for sep in (None, ";", ","):
        try:
            df_contacts = pd.read_csv(contacts_path, sep=sep, engine="python", dtype=str, on_bad_lines="skip")
            break
        except Exception:
            continue
    else:
        df_contacts = pd.read_csv(contacts_path, dtype=str, on_bad_lines="skip")

    expected_cols = ["CONTACT_UUID","CEP","IMAGENS","PDFS","EXCEL","AUDIOS","DOCS","OUTROS"]
    for c in expected_cols:
        if c not in df_contacts.columns:
            df_contacts[c] = ""

    df_contacts["CEP"] = df_contacts["CEP"].apply(normalize_cep)
    df_contacts["UF"]  = df_contacts["CEP"].apply(cep_to_uf)

    # logs (já estava ok)
    for sep in (None, ";", ","):
        try:
            df_logs = pd.read_csv(logs_path, sep=sep, engine="python", dtype=str, on_bad_lines="skip")
            break
        except Exception:
            continue
    else:
        df_logs = pd.read_csv(logs_path, dtype=str, on_bad_lines="skip")

    if "Contact UUID" in df_logs.columns:
        df_logs.rename(columns={"Contact UUID":"CONTACT_UUID"}, inplace=True)
    for col in ["Seção","Subseção","frete","subtotal"]:
        if col not in df_logs.columns: df_logs[col] = ""

    df_logs["frete_val"]    = df_logs["frete"].apply(parse_money)
    df_logs["subtotal_val"] = df_logs["subtotal"].apply(parse_money)
    return df_contacts, df_logs


try:
    df_contacts, df_logs = load_contacts_and_logs(ARQ_CONTACTS, ARQ_LOGS)
except Exception as e:
    st.error(f"Erro ao carregar arquivos base: {e}")
    st.stop()

# ==== Helpers UI ====
def kpi_card(container, label: str, value: str):
    plain = re.sub(r"<[^>]*>", "", str(value))
    size_px = 24 if len(plain) > 16 else 28
    container.markdown(
        f"""
        <div style="
            padding:12px 16px;
            border-radius:12px;
            background:#111;
            border:1px solid #2a2a2a;
            text-align:center;">
          <div style="font-size:13px;color:#bbb;margin-bottom:6px;">{label}</div>
          <div style="
              font-size:{size_px}px;font-weight:700;line-height:1.1;color:#fff;
              white-space:nowrap;font-variant-numeric:tabular-nums;">
            {value}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def fmt_int(n):
    try:
        return f"{int(float(n)):,}".replace(",", ".")
    except Exception:
        return "0"

def fmt_brl(n):
    try:
        v = float(n)
    except Exception:
        v = 0.0
    return f"R$ {v:,.2f}".replace(",", "X").replace(".", ",").replace("X",".")

def fmt_brl_nbsp(n):
    return fmt_brl(n).replace("R$ ", "R$&nbsp;")

# ==== Componentes de mídia: paginação genérica e por tipo ====

def _pagination_controls(state_key: str, total: int, per_page: int = 10):
    total_pages = max(1, math.ceil(total / per_page))
    page_key = f"{state_key}_page"
    if page_key not in st.session_state:
        st.session_state[page_key] = 1

    nav_left, nav_mid, nav_right = st.columns([1, 2, 1])
    with nav_left:
        if st.button("⬅️ Anterior", use_container_width=True, disabled=st.session_state[page_key] <= 1, key=f"{page_key}_prev"):
            st.session_state[page_key] = max(1, st.session_state[page_key] - 1)
    with nav_mid:
        st.write("")
        st.markdown(
            f"<div style='text-align:center;color:#bbb;'>Página <b>{st.session_state[page_key]}</b> / {total_pages} &nbsp;•&nbsp; Total: {total}</div>",
            unsafe_allow_html=True,
        )
    with nav_right:
        if st.button("Próxima ➡️", use_container_width=True, disabled=st.session_state[page_key] >= total_pages, key=f"{page_key}_next"):
            st.session_state[page_key] = min(total_pages, st.session_state[page_key] + 1)

    p = st.session_state[page_key]
    start = (p - 1) * per_page
    end   = min(start + per_page, total)
    return start, end

def _flatten_items(df_contacts: pd.DataFrame, colname: str):
    """Transforma links da coluna colname em [{'contact_id','url','name'}]."""
    items = []
    for _, row in df_contacts.iterrows():
        cid = row.get("CONTACT_UUID", "")
        for u in split_links(row.get(colname, "")):
            items.append({"contact_id": cid, "url": u, "name": _filename_from_url(u)})
    return items

def render_images_paginated(df_contacts: pd.DataFrame, state_key="img", per_page=10, cols=5):
    """Mostra imagens paginadas (10 por página, 5×2) com um badge não-selecionável do CONTACT_UUID."""
    # CSS para o badge (não copiável)
    st.markdown("""
    <style>
    .img-card { position: relative; border-radius: 10px; overflow: hidden; }
    .img-card img { display: block; width: 100%; height: auto; }
    .img-badge {
        position: absolute; right: 8px; bottom: 8px;
        background: rgba(0,0,0,0.55);
        color: #fff; font-size: 12px; padding: 4px 8px; border-radius: 8px;
        user-select: text;     /* permite copiar */
        pointer-events: auto;  /* permite selecionar */
        font-family: monospace; /* fica mais legível */
    }
    </style>
    """, unsafe_allow_html=True)



    # Achatar links de imagem
    items = []
    for _, row in df_contacts.iterrows():
        cid = row.get("CONTACT_UUID", "")
        for u in split_links(row.get("IMAGENS", "")):
            items.append({"contact_id": cid, "url": u})

    total = len(items)
    if total == 0:
        st.info("Nada para mostrar aqui.")
        return

    # paginação (10 por página)
    total_pages = max(1, math.ceil(total / per_page))
    page_key = f"{state_key}_page"
    if page_key not in st.session_state:
        st.session_state[page_key] = 1

    nav_left, nav_mid, nav_right = st.columns([1, 2, 1])
    with nav_left:
        if st.button("⬅️ Anterior", use_container_width=True, disabled=st.session_state[page_key] <= 1, key=f"{page_key}_prev"):
            st.session_state[page_key] = max(1, st.session_state[page_key] - 1)
    with nav_mid:
        st.write("")
        st.markdown(
            f"<div style='text-align:center;color:#bbb;'>Página <b>{st.session_state[page_key]}</b> / {total_pages} &nbsp;•&nbsp; Total: {total}</div>",
            unsafe_allow_html=True,
        )
    with nav_right:
        if st.button("Próxima ➡️", use_container_width=True, disabled=st.session_state[page_key] >= total_pages, key=f"{page_key}_next"):
            st.session_state[page_key] = min(total_pages, st.session_state[page_key] + 1)

    p = st.session_state[page_key]
    start = (p - 1) * per_page
    end   = min(start + per_page, total)
    page_items = items[start:end]

    # grade 5×2
    def _card_html(url, cid_full):
        return f"""
        <div class="img-card">
        <img src="{url}" />
        <div class="img-badge">{cid_full}</div>   <!-- agora é o UUID completo -->
        </div>
        """



    # linha 1 (5)
    # linha 1
    top_cols = st.columns(cols)
    for i, item in enumerate(page_items[:cols]):
        with top_cols[i]:
            st.markdown(_card_html(item["url"], item["contact_id"]), unsafe_allow_html=True)

    # linha 2
    second_row = page_items[cols:]
    if second_row:
        bot_cols = st.columns(cols)
        for i, item in enumerate(second_row):
            with bot_cols[i]:
                st.markdown(_card_html(item["url"], item["contact_id"]), unsafe_allow_html=True)



# ==== Renderizações SIMPLES (sem paginação) para as outras mídias ====
def render_audio_list(df, max_por_contato=30):
    total = 0
    for _, row in df.iterrows():
        urls = split_links(row.get("AUDIOS", ""))
        if not urls:
            continue
        urls = urls[:max_por_contato]
        with st.expander(f"CONTACT_UUID: {row['CONTACT_UUID']}  •  Áudios: {len(urls)}", expanded=False):
            for u in urls:
                st.audio(u)
        total += len(urls)
    if total == 0:
        st.info("Nenhum áudio para exibir.")

def render_link_list(df, colname: str, label: str, max_por_contato=50):
    total = 0
    for _, row in df.iterrows():
        urls = split_links(row.get(colname, ""))
        if not urls:
            continue
        urls = urls[:max_por_contato]
        with st.expander(f"CONTACT_UUID: {row['CONTACT_UUID']}  •  {label}: {len(urls)}", expanded=False):
            for u in urls:
                name = _filename_from_url(u)
                st.markdown(f"- [{name}]({u})")
        total += len(urls)
    if total == 0:
        st.info(f"Nenhum(a) {label.lower()} para exibir.")


def _pick_contact_df(df_contacts: pd.DataFrame):
    st.subheader("🗂️ Mídias enviadas pelos clientes")
    contacts_order = ["<todos>"] + sorted(df_contacts["CONTACT_UUID"].unique().tolist())
    # reset de página ao trocar contato
    prev_choice = st.session_state.get("_last_contact_choice")
    contact_filter = st.selectbox("Filtrar por CONTACT_UUID", contacts_order, index=0)
    if prev_choice != contact_filter:
        for k in list(st.session_state.keys()):
            if k.endswith("_page"):
                st.session_state.pop(k, None)
        st.session_state["_last_contact_choice"] = contact_filter
    return df_contacts if contact_filter == "<todos>" else df_contacts[df_contacts["CONTACT_UUID"] == contact_filter]

# =========================
# PÁGINAS
# =========================
if nav == "📊 KPIs & Mapa":
    # KPIs
    total_contatos = df_contacts["CONTACT_UUID"].nunique()
    frete_total    = df_logs["frete_val"].sum()
    subtotal_total = df_logs["subtotal_val"].sum()

    qtd_imagens = count_links(df_contacts["IMAGENS"])
    qtd_audios  = count_links(df_contacts["AUDIOS"])
    qtd_pdfs    = count_links(df_contacts["PDFS"])
    qtd_excel   = count_links(df_contacts["EXCEL"])

    c1, c2, c3 = st.columns(3)
    kpi_card(c1, "Contatos totais", fmt_int(total_contatos))
    kpi_card(c2, "Frete total",     fmt_brl_nbsp(frete_total))
    kpi_card(c3, "Subtotal",        fmt_brl_nbsp(subtotal_total))

    c4, c5, c6, c7 = st.columns(4)
    kpi_card(c4, "Imagens", fmt_int(qtd_imagens))
    kpi_card(c5, "Áudios",  fmt_int(qtd_audios))
    kpi_card(c6, "PDFs",    fmt_int(qtd_pdfs))
    kpi_card(c7, "Excel",   fmt_int(qtd_excel))

    st.divider()

    # Mapa por UF
    st.subheader("🗺️ Concentração por UF (com base nos CEPs)")
    uf_counts = (
        df_contacts["UF"].value_counts(dropna=True)
        .rename_axis("UF").reset_index(name="count")
    )
    uf_counts = uf_counts[uf_counts["UF"].isin(UF_CENTROIDS)].copy()

    if not uf_counts.empty:
        uf_counts["lat"] = uf_counts["UF"].apply(lambda u: UF_CENTROIDS[u][0])
        uf_counts["lon"] = uf_counts["UF"].apply(lambda u: UF_CENTROIDS[u][1])
        max_count = uf_counts["count"].max()
        uf_counts["radius"] = uf_counts["count"].apply(
            lambda c: 40000 + int(120000 * (c / max_count if max_count else 0))
        )

        tile_layer = pdk.Layer(
            "TileLayer",
            data="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
            min_zoom=0, max_zoom=19, tile_size=256,
            attribution="© OpenStreetMap contributors",
        )

        scatter = pdk.Layer(
            "ScatterplotLayer",
            data=uf_counts,
            get_position='[lon, lat]',
            get_radius="radius",
            pickable=True, auto_highlight=True, stroked=True,
            get_fill_color=[255, 165, 0, 180],   # laranja (RGBA)
            get_line_color=[255, 140, 0, 220],   # laranja-escuro na borda
            line_width_min_pixels=1.5,
        )

        view_state = pdk.ViewState(latitude=-14.2350, longitude=-51.9253, zoom=4.2)
        deck = pdk.Deck(
            layers=[tile_layer, scatter],
            initial_view_state=view_state,
            map_provider=None, map_style=None,
            tooltip={"text": "{UF}: {count} contatos"},
        )
        st.pydeck_chart(deck, use_container_width=True)
    else:
        st.info("Nenhum CEP válido para mapear.")

    st.divider()

    # ===== Gráficos Seção/Subseção =====
    sec_counts = (
        df_logs["Seção"].fillna("")
        .replace({"#N/A": ""})
        .pipe(lambda s: s[s != ""])
        .value_counts()
    )

    title_col, filter_col = st.columns([3, 2])
    with title_col:
        st.subheader("📊 Principais Seções e Subseções")
    with filter_col:
        sec_opts = ["<todas>"] + sec_counts.index.tolist()
        sec_sel = st.selectbox("Filtrar Subseções", sec_opts, index=0)

    left, right = st.columns(2)

    # estilo dark
    plt.style.use("dark_background")

    with left:
        top_n = st.slider("Top N seções", 5, 30, 10, 1)
        if not sec_counts.empty:
            top_secs = sec_counts.head(top_n)
            fig1, ax1 = plt.subplots(facecolor="#0e1117")  # cor fundo igual Streamlit dark
            ax1.set_facecolor("#0e1117")
            ax1.bar(top_secs.index, top_secs.values, color="#FF8C00")  # barras laranja
            ax1.set_xlabel("Seção", color="white")
            ax1.set_ylabel("Quantidade", color="white")
            ax1.set_title("Top Seções", color="white")
            ax1.tick_params(colors="white")
            for label in ax1.get_xticklabels():
                label.set_rotation(45)
                label.set_horizontalalignment("right")
            st.pyplot(fig1, clear_figure=True)
        else:
            st.info("Sem dados de 'Seção'.")

    with right:
        top_m = st.slider("Top M subseções", 5, 30, 10, 1)
        if sec_sel == "<todas>":
            sub_counts = (
                df_logs["Subseção"].fillna("")
                .replace({"#N/A": ""})
                .pipe(lambda s: s[s != ""])
                .value_counts()
            )
        else:
            filt = df_logs["Seção"].fillna("").eq(sec_sel)
            sub_counts = (
                df_logs.loc[filt, "Subseção"].fillna("")
                .replace({"#N/A": ""})
                .pipe(lambda s: s[s != ""])
                .value_counts()
            )

        if not sub_counts.empty:
            top_subs = sub_counts.head(top_m)
            fig2, ax2 = plt.subplots(facecolor="#0e1117")
            ax2.set_facecolor("#0e1117")
            ax2.bar(top_subs.index, top_subs.values, color="#FF8C00")
            ax2.set_xlabel("Subseção", color="white")
            ax2.set_ylabel("Quantidade", color="white")
            ax2.set_title(
                f"Top Subseções ({'todas' if sec_sel=='<todas>' else sec_sel})",
                color="white"
            )
            ax2.tick_params(colors="white")
            for label in ax2.get_xticklabels():
                label.set_rotation(45)
                label.set_horizontalalignment("right")
            st.pyplot(fig2, clear_figure=True)
        else:
            st.info("Sem dados de 'Subseção'.")

# ======= Páginas de mídias (paginadas 10 = 5×2) =======
# ======= Páginas de mídias =======
# ======= Páginas de mídias (paginadas 10 = 5×2) =======
elif nav == "🖼️ Imagens":
    df_media = _pick_contact_df(df_contacts)
    # 10 por página, grade 5x2
    render_images_paginated(df_media, state_key="img", per_page=10, cols=5)

# ======= Páginas de mídias =======
elif nav == "🖼️ Imagens":
    df_media = _pick_contact_df(df_contacts)
    # Somente IMAGENS com paginação (10 por página, 5x2)
    render_images_paginated(df_media, state_key="img", per_page=10, cols=5)

elif nav == "🎧 Áudios":
    df_media = _pick_contact_df(df_contacts)
    c = st.slider("Máx. áudios por contato", 10, 100, 30, 5)
    render_audio_list(df_media, max_por_contato=c)  # <- sem paginação

elif nav == "📄 PDFs":
    df_media = _pick_contact_df(df_contacts)
    c = st.slider("Máx. PDFs por contato", 10, 100, 50, 5)
    render_link_list(df_media, "PDFS", "PDFs", max_por_contato=c)  # <- sem paginação

elif nav == "📊 Excel":
    df_media = _pick_contact_df(df_contacts)
    c = st.slider("Máx. arquivos Excel por contato", 10, 100, 50, 5)
    render_link_list(df_media, "EXCEL", "Arquivos Excel", max_por_contato=c)  # <- sem paginação

elif nav == "📝 Docs":
    df_media = _pick_contact_df(df_contacts)
    c = st.slider("Máx. Docs por contato", 10, 100, 50, 5)
    render_link_list(df_media, "DOCS", "Docs", max_por_contato=c)  # <- sem paginação

elif nav == "📦 Outros":
    df_media = _pick_contact_df(df_contacts)
    c = st.slider("Máx. Outros por contato", 10, 100, 50, 5)
    render_link_list(df_media, "OUTROS", "Outros", max_por_contato=c)  # <- sem paginação





elif nav == "💬 Sentimentos (BI)":
    st.subheader("💬 Sentimentos — Business Intelligence ")

    @st.cache_data(show_spinner=False)
    def _read_csv_best(path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        for sep in (None, ";", ","):
            try:
                df = pd.read_csv(path, sep=sep, dtype=str, engine="python")
                return df.fillna("")
            except Exception:
                continue
        try:
            return pd.read_csv(path, dtype=str).fillna("")
        except Exception:
            return pd.DataFrame()

    def _rename_first_match(df: pd.DataFrame, target: str, candidates: list[str]):
        cols = {c.lower().strip(): c for c in df.columns}
        for cand in candidates:
            key = cand.lower().strip()
            if key in cols:
                df.rename(columns={cols[key]: target}, inplace=True)
                return True
        return False

    def _ensure_columns(df: pd.DataFrame, wanted: list[str]):
        for w in wanted:
            if w not in df.columns:
                df[w] = ""

    def _normalize_per_message(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty: return df
        _rename_first_match(df, "contact_id", ["contact_id", "CONTACT_UUID", "Contact UUID", "contact uuid"])
        _rename_first_match(df, "idx",        ["idx", "index", "message_idx", "mensagem_idx"])
        _rename_first_match(df, "date",       ["date", "Date", "datetime", "timestamp", "created_at"])
        _rename_first_match(df, "sentiment",  ["sentiment", "Sentimento", "sent_msg_sentiment"])
        _rename_first_match(df, "confidence", ["confidence", "conf", "sent_msg_confidence"])
        if not _rename_first_match(df, "detalhe", ["detalhe", "mini_summary", "reason", "sent_msg_summary", "summary"]):
            df["detalhe"] = df.get("detalhe", df.get("mini_summary", df.get("reason", df.get("sent_msg_summary", df.get("summary", "")))))
        _ensure_columns(df, ["contact_id", "idx", "date", "sentiment", "confidence", "detalhe"])
        df["idx"] = pd.to_numeric(df.get("idx"), errors="coerce")
        df["confidence"] = pd.to_numeric(df.get("confidence"), errors="coerce")
        df["date_dt"] = pd.to_datetime(df.get("date"), errors="coerce")
        df["sentiment"] = df.get("sentiment", "").astype(str).str.lower()
        by_cols = [c for c in ["contact_id", "idx"] if c in df.columns]
        if by_cols:
            df = df.sort_values(by_cols, kind="mergesort")
        return df

    def _normalize_overall(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty: return df
        _rename_first_match(df, "contact_id",         ["contact_id", "CONTACT_UUID", "Contact UUID", "contact uuid"])
        _rename_first_match(df, "overall_sentiment",  ["overall_sentiment", "sentiment", "Sentimento geral"])
        _rename_first_match(df, "overall_confidence", ["overall_confidence", "confidence", "conf", "Confiança geral"])
        if not _rename_first_match(df, "overall_summary", ["overall_summary", "summary", "resumo"]):
            df["overall_summary"] = df.get("overall_summary", df.get("summary", ""))
        if not _rename_first_match(df, "mensagens_avaliadas", ["mensagens_avaliadas", "messages_count", "n_messages", "qtd_mensagens", "num_mensagens"]):
            df["mensagens_avaliadas"] = df.get("mensagens_avaliadas", "")
        _ensure_columns(df, ["contact_id", "overall_sentiment", "overall_confidence", "overall_summary", "mensagens_avaliadas"])
        df["overall_confidence"] = pd.to_numeric(df.get("overall_confidence"), errors="coerce")
        df["overall_sentiment"]  = df.get("overall_sentiment", "").astype(str).str.lower()
        return df

    @st.cache_data(show_spinner=False)
    def _load_sent_bi(pm_path: Path, ov_path: Path):
        df_pm_raw = _read_csv_best(pm_path)
        df_ov_raw = _read_csv_best(ov_path)
        df_pm = _normalize_per_message(df_pm_raw.copy())
        df_ov = _normalize_overall(df_ov_raw.copy())
        return df_pm, df_ov

    df_pm, df_ov = _load_sent_bi(PER_MESSAGE_CSV, OVERALL_CSV)

    if df_pm.empty and df_ov.empty:
        st.info("Não encontrei os CSVs de sentimento ou vieram vazios. Confira os arquivos.")
        st.stop()

    miss_pm = [c for c in ["contact_id", "idx", "date", "sentiment", "confidence", "detalhe"] if c not in df_pm.columns]
    miss_ov = [c for c in ["contact_id", "overall_sentiment", "overall_confidence", "overall_summary"] if c not in df_ov.columns]
    if miss_pm:
        st.warning(f"per_message: colunas ausentes normalizadas/criadas: {', '.join(miss_pm)}")
    if miss_ov:
        st.warning(f"overall: colunas ausentes normalizadas/criadas: {', '.join(miss_ov)}")

    tabs = st.tabs(["🧩 Por Mensagem", "🧭 Por Interação (Geral)"])

    with tabs[0]:
        st.markdown("#### Filtros — Mensagens")
        col1, col2, col3, col4 = st.columns([1.2, 1, 1.4, 1.4])
        s_opts = sorted(df_pm["sentiment"].dropna().unique().tolist()) if not df_pm.empty else []
        default_sel = ["negativo"] if "negativo" in s_opts else s_opts
        with col1:
            sent_sel = st.multiselect("Sentimentos", options=s_opts, default=default_sel)
        with col2:
            conf_min = st.slider("Confiança mínima", 0.0, 1.0, 0.0, 0.05)
        with col3:
            if not df_pm.empty and df_pm["date_dt"].notna().any():
                dmin = pd.to_datetime(df_pm["date_dt"].min()).date()
                dmax = pd.to_datetime(df_pm["date_dt"].max()).date()
                period = st.date_input("Período", value=(dmin, dmax))
            else:
                period = None
        with col4:
            txt = st.text_input("Buscar texto (detalhe)")

        df_f = df_pm.copy()
        if sent_sel:
            df_f = df_f[df_f["sentiment"].isin(sent_sel)]
        if conf_min > 0:
            df_f = df_f[df_f["confidence"].fillna(0) >= conf_min]
        if period and isinstance(period, (list, tuple)) and len(period) == 2:
            d0 = pd.to_datetime(period[0]); d1 = pd.to_datetime(period[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
            df_f = df_f[(df_f["date_dt"] >= d0) & (df_f["date_dt"] <= d1)]
        if txt:
            df_f = df_f[df_f.get("detalhe","").str.contains(txt, case=False, na=False)]

        k1,k2,k3,k4 = st.columns(4)
        total_msgs = int(df_pm.shape[0]) if not df_pm.empty else 0
        total_filtradas = int(df_f.shape[0]) if not df_f.empty else 0
        contatos_filtrados = int(df_f["contact_id"].nunique()) if ("contact_id" in df_f.columns and not df_f.empty) else 0
        conf_media = float(df_f["confidence"].mean()) if not df_f.empty else 0.0

        kpi_card(k1, "Mensagens (todas)", fmt_int(total_msgs))
        kpi_card(k2, "Mensagens (filtradas)", fmt_int(total_filtradas))
        kpi_card(k3, "Contatos (filtrados)", fmt_int(contatos_filtrados))
        kpi_card(k4, "Confiança média", f"{conf_media:.2f}")

        st.markdown("#### Mensagens filtradas")
        cols_show = [c for c in ["contact_id","idx","date","sentiment","confidence","detalhe"] if c in df_f.columns]
        st.dataframe(df_f[cols_show], use_container_width=True, height=350)

        

    with tabs[1]:
        st.markdown("#### Filtros — Interação Geral ")
        c1, c2 = st.columns([1.2, 1])
        s2_opts = sorted(df_ov["overall_sentiment"].dropna().unique().tolist()) if not df_ov.empty else []
        default2 = ["negativo"] if "negativo" in s2_opts else s2_opts
        with c1:
            sent2 = st.multiselect("Sentimentos (overall)", options=s2_opts, default=default2)
        with c2:
            conf2_min = st.slider("Confiança mínima (overall)", 0.0, 1.0, 0.0, 0.05)

        df_ov_f = df_ov.copy()
        if sent2:
            df_ov_f = df_ov_f[df_ov_f["overall_sentiment"].isin(sent2)]
        if conf2_min > 0:
            df_ov_f = df_ov_f[df_ov_f["overall_confidence"].fillna(0) >= conf2_min]

        k1,k2 = st.columns(2)
        kpi_card(k1, "Interações (filtradas)", fmt_int(df_ov_f.shape[0] if not df_ov_f.empty else 0))
        neg_rate = (df_ov_f["overall_sentiment"].eq("negativo").mean()*100) if not df_ov_f.empty else 0
        kpi_card(k2, "% Negativo (filtrado)", f"{neg_rate:.1f}%")

        st.markdown("#### Interações (overall) filtradas")
        cols_overall = [c for c in ["contact_id","overall_sentiment","overall_confidence","overall_summary","mensagens_avaliadas"] if c in df_ov_f.columns]
        st.dataframe(df_ov_f[cols_overall], use_container_width=True, height=350)

        

# Rodapé
st.caption("Fonte: contatos/logs tratados e CSVs de sentimento (per_message/overall).")
