import streamlit as st
import pandas as pd
import numpy as np
import datetime
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
import pystac_client
import planetary_computer
import odc.stac

# ------------------------------------------------------------------------------
# 1. CONFIGURAÇÃO DA PÁGINA E ESTILO VISUAL
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Monitoramento Radar — Sentinel-1 RTC (MPC)",
    page_icon="🛰️",
    layout="wide"
)

# Pequeno ajuste de CSS para deixar o layout mais limpo e os cartões mais bonitos
st.markdown("""
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 12px 16px;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🛰️ Monitoramento por Radar — Sentinel-1 RTC (MPC)")
st.caption(
    "Polarização VH | Filtro Boxcar 5×5 (dados obtidos em escala linear e convertidos para dB) | "
    "Consulta otimizada via odc-stac"
)

# Estado inicial da coordenada (permite clique no mapa + digitação manual)
if "coords_txt" not in st.session_state:
    st.session_state["coords_txt"] = "-17.345491, -56.031041"

def parse_coords(txt):
    try:
        partes = txt.replace(";", ",").split(",")
        if len(partes) != 2:
            return None, None
        lat = float(partes[0].strip())
        lon = float(partes[1].strip())
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return lat, lon
    except ValueError:
        pass
    return None, None

# ------------------------------------------------------------------------------
# 2. FUNÇÃO DE EXTRAÇÃO RÁPIDA NO MPC (odc-stac)
# ------------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def extrair_s1_rtc_vh(lat, lon, data_ini, data_fim):
    # Margem pequena ao redor do ponto para garantir uma janela de 5x5 pixels (~50m x 50m)
    delta = 0.0006
    bbox = [lon - delta, lat - delta, lon + delta, lat + delta]
    dt_str = f"{data_ini}/{data_fim}"

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    search = catalog.search(
        collections=["sentinel-1-rtc"],
        bbox=bbox,
        datetime=dt_str,
    )
    items = list(search.items())
    if not items:
        return pd.DataFrame()

    # Carrega SOMENTE a banda VH e apenas o recorte ao redor do ponto
    ds = odc.stac.load(
        items,
        bands=["vh"],
        bbox=bbox,
        resolution=10,  # 10 metros (resolução nativa do S1 RTC)
        chunks={},      # Leitura lazy/otimizada
        groupby="solar_day",
    )

    # Boxcar 5x5 em escala linear: média espacial de todos os pixels do recorte por data
    vh_lin = ds["vh"].where(ds["vh"] > 0).mean(dim=["x", "y"], skipna=True).compute()

    # Converte para DataFrame e transforma para decibéis (dB)
    df = vh_lin.to_dataframe(name="vh_lin").reset_index()
    df = df.dropna(subset=["vh_lin"])
    if df.empty:
        return df

    df["data"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
    df["VH_dB"] = 10.0 * np.log10(np.maximum(df["vh_lin"], 1e-6))
    df = df.sort_values("data").reset_index(drop=True)
    return df[["data", "VH_dB"]]

# ------------------------------------------------------------------------------
# 3. BARRA LATERAL (ENTRADAS E MAPA)
# ------------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Parâmetros da consulta")

    coords_input = st.text_input(
        "Coordenadas (lat, lon):",
        value=st.session_state["coords_txt"],
        help="Digite no formato latitude, longitude separados por vírgula ou clique no mapa abaixo."
    )
    st.session_state["coords_txt"] = coords_input

    col1, col2 = st.columns(2)
    with col1:
        data_ini = st.date_input(
            "Início (AAAA-MM-DD)",
            value=datetime.date(2024, 1, 1),
            format="YYYY-MM-DD"
        )
    with col2:
        data_fim = st.date_input(
            "Fim (AAAA-MM-DD)",
            value=datetime.date(2025, 12, 31),
            format="YYYY-MM-DD"
        )

    st.caption("Período máximo permitido: **5 anos (1827 dias)**.")
    btn_gerar = st.button("🛰️ Consultar MPC e Gerar Gráfico", type="primary", use_container_width=True)

    st.divider()

    lat_atual, lon_atual = parse_coords(st.session_state["coords_txt"])
    if lat_atual is None:
        lat_atual, lon_atual = -17.345491, -56.031041

    st.caption("Clique no mapa para atualizar o ponto:")
    m = folium.Map(
        location=[lat_atual, lon_atual],
        zoom_start=12,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri"
    )
    folium.CircleMarker(
        location=[lat_atual, lon_atual],
        radius=8,
        color="#FF3B30",       # Cor da borda
        weight=2.5,            # Espessura da borda
        fill=True,
        fill_color="#FFCC00",  # Cor do preenchimento
        fill_opacity=0.6,
        tooltip="Ponto selecionado"
    ).add_to(m)

    map_data = st_folium(m, height=260, use_container_width=True, returned_objects=["last_clicked"])

    if map_data and map_data.get("last_clicked"):
        click_lat = map_data["last_clicked"]["lat"]
        click_lon = map_data["last_clicked"]["lng"]
        novo_txt = f"{click_lat:.6f}, {click_lon:.6f}"
        if novo_txt != st.session_state["coords_txt"]:
            st.session_state["coords_txt"] = novo_txt
            st.rerun()

# ------------------------------------------------------------------------------
# 4. PAINEL PRINCIPAL (MÉTRICAS E GRÁFICO PLOTLY)
# ------------------------------------------------------------------------------
if btn_gerar:
    lat, lon = parse_coords(st.session_state["coords_txt"])
    if lat is None:
        st.error("Coordenada inválida! Use o formato: `-17.345491, -56.031041`")
    elif data_ini >= data_fim:
        st.error("Período inválido! A data inicial deve ser anterior à data final.")
    elif (data_fim - data_ini).days > 1827:
        st.error("Período muito longo! Selecione um intervalo máximo de **5 anos (1827 dias)**.")
    else:
        with st.spinner("Consultando Sentinel-1 RTC (VH) no Microsoft Planetary Computer..."):
            try:
                df_s1 = extrair_s1_rtc_vh(lat, lon, str(data_ini), str(data_fim))
                if df_s1.empty:
                    st.warning("Nenhuma cena Sentinel-1 RTC encontrada para esse ponto/período.")
                else:
                    st.session_state["df_s1"] = df_s1
                    st.session_state["ultimo_ponto"] = f"{lat:.6f}, {lon:.6f}"
            except Exception as e:
                st.error(f"Erro ao consultar o MPC: {e}")

if "df_s1" in st.session_state and not st.session_state["df_s1"].empty:
    df = st.session_state["df_s1"]
    ultimo_ponto = st.session_state["ultimo_ponto"]
    ponto_slug = ultimo_ponto.replace(", ", "_").replace(".", "p")

    st.subheader("Backscatter (dB) — Sentinel-1 RTC | Polarização VH")
    st.caption(f"Ponto consultado: `{ultimo_ponto}`")

    # Cartões de resumo (KPIs)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Observações", f"{len(df)}")
    m2.metric("VH Médio", f"{df['VH_dB'].mean():.2f} dB")
    m3.metric("VH Mínimo", f"{df['VH_dB'].min():.2f} dB")
    m4.metric("VH Máximo", f"{df['VH_dB'].max():.2f} dB")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["data"],
        y=df["VH_dB"],
        mode="lines+markers",
        name="VH (dB)",
        line=dict(color="#0F172A", width=2.2),
        marker=dict(color="#0F172A", size=5.5, symbol="square"),
        hovertemplate="<b>VH (S1 RTC)</b><br>Data: %{x|%d/%m/%Y}<br>VH: %{y:.2f} dB<extra></extra>"
    ))
    fig.update_layout(
        title=dict(
            text=(
                f"<b>Sentinel-1 RTC — Backscatter VH (dB)</b><br>"
                f"<span style='font-size:13px; color:#475569;'>"
                f"Coordenadas: {ultimo_ponto}</span>"
            ),
            x=0,
            xanchor="left",
            y=0.96
        ),
        height=510,
        margin=dict(t=75, r=24, b=65, l=65),
        xaxis=dict(
            title="Data de observação",
            dtick="M3",           # Força marcações de 3 em 3 meses
            tickformat="%m/%Y",   # Ex: 01/2024, 04/2024, 07/2024
            tickangle=-35,        # Inclina levemente para não encavalar
            showgrid=True,
            gridcolor="#F1F5F9"
        ),
        yaxis=dict(
            title="<b>Backscatter VH (dB)</b>",
            showgrid=True,
            gridcolor="#E2E8F0",
            zeroline=False
        ),
        hovermode="x unified",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF"
    )

    config_plotly = {
        "toImageButtonOptions": {
            "format": "png",
            "filename": f"s1_rtc_vh_{ponto_slug}",
            "height": 540,
            "width": 1100,
            "scale": 2  # Exporta em alta resolução
        }
    }

    with st.container(border=True):
        st.plotly_chart(fig, use_container_width=True, config=config_plotly)

    # Botão de download do CSV com lat e lon incluídos
    lat_str, lon_str = [p.strip() for p in ultimo_ponto.split(",")]
    df_csv = df.copy()
    df_csv["lat"] = float(lat_str)
    df_csv["lon"] = float(lon_str)

    csv = df_csv.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Baixar série VH em CSV",
        data=csv,
        file_name=f"sentinel1_rtc_vh_{ponto_slug}.csv",
        mime="text/csv"
    )
else:
    st.info("Informe as coordenadas (ou clique no mapa), defina o período e clique em **Consultar MPC e Gerar Gráfico**.")
