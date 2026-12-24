import base64
import io
import os
import re

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from slike import (
    MIN_PX_MM,
    NACINI,
    izrezi_listic_rocno,
    izrezi_najdbo,
    je_standardni,
    nalozi_sliko_rgb,
    narisi_pregled,
    obarvaj_kapljice_rdece,
    obdelaj_listic,
    poisci_listice,
    prikazi_rocni_izrez,
    pripravi_png_slike,
)

st.set_page_config(page_title="Analiza lističev", layout="wide")


def _uporabi_nov_parameter_sirine():
    """Preveri, ali trenutna različica Streamlit podpira width='stretch'."""
    try:
        deli = []
        for del_v in st.__version__.split(".")[:2]:
            stevke = "".join(c for c in del_v if c.isdigit())
            deli.append(int(stevke) if stevke else 0)
        return tuple(deli) >= (1, 50)
    except (ValueError, AttributeError):
        return False


_POLNA_SIRINA_KWARGS = (
    {"width": "stretch"} if _uporabi_nov_parameter_sirine() else {"use_container_width": True}
)

# Nativna kamera pošilja izvirno datoteko. Canvas in JPEG kodiranje nista potrebna.
VELIKOST_DELA = 384 * 1024
MEJA_KAMERE = 200 * 1024 * 1024
HTML_KODA_KAMERE = """<!DOCTYPE html>
<html lang="sl">
<meta charset="utf-8">
<style>
body { margin: 0; font: 15px/1.45 system-ui, sans-serif; color: #64748b; }
label, button { display: inline-block; cursor: pointer; border: 0; border-radius: 9px;
 background: #086958; color: white; font: 600 15px/1.4 system-ui; padding: 11px 18px; }
label:hover, label:focus { background: #045146; }
input { position:absolute; width:1px; height:1px; opacity:0; }
input:focus + label { outline: 2px solid #309fff; }
button[hidden] {display:none}
#status { font-size: 13px; padding: 8px 0; }
</style>
<body>
<input id="cam" type="file" accept="image/*" capture="environment">
<label for="cam">Odpri kamero telefona</label>
<button id="retry" hidden>Poskusi znova</button>
<div id="status" role="status">Zadnja kamera, če jo brskalnik podpira.</div>
<script>
const input = document.getElementById("cam");
const status = document.getElementById("status");
const retry = document.getElementById("retry");
let active = null, timer = null, chunkSize = 393216, limit = 209715200;
function message(type, data) {
  window.parent.postMessage({isStreamlitMessage:true, type:"streamlit:"+type, ...data},"*");
}
function show(text, error=false) {
  status.textContent = text;
  retry.hidden = !error;
  message("setFrameHeight", {height:document.body.scrollHeight+6});
}
function send(a) {
  if (a !== active || !a.data) return;
  clearTimeout(timer);
  if (a.attempt >= 5) { show("Prenos je prekinjen. Nadaljujte s ponovnim poskusom.", true); return; }
  message("setComponentValue", {dataType:"json",value:{
    id:a.id, name:a.file.name, size:a.file.size, offset:a.offset,
    data:a.data, attempt:++a.attempt
  }});
  show("Prenos izvirnika · " + Math.floor(100*a.offset/a.file.size) + " %");
  timer = setTimeout(()=>send(a), 8000);
}
function read(a) {
  clearTimeout(timer);
  a.attempt = 0;
  a.data = null;
  const offset = a.offset;
  const reader = new FileReader();
  reader.onload = () => {
    if (active !== a || a.offset !== offset) return;
    a.data = reader.result.split(",")[1];
    send(a);
  };
  reader.onerror = () => show("Branje fotografije ni uspelo.", true);
  reader.readAsDataURL(a.file.slice(offset, offset+chunkSize));
}
input.addEventListener("change", () => {
  const file = input.files[0];
  if (!file) return;
  clearTimeout(timer);
  active = null;
  input.value = "";
  if (!file.size || file.size > limit) {show("Izberite fotografijo velikosti do 200 MB."); return;}
  active = {file, id:String(Date.now())+"-"+String(Math.random()).slice(2), offset:0};
  read(active);
});
retry.addEventListener("click", () => { if (active) read(active); });
window.addEventListener("message", e => {
  if (e.source !== window.parent || !e.data || e.data.type !== "streamlit:render") return;
  const args = e.data.args;
  chunkSize = args.chunk_size; limit = args.limit;
  const ack = args.ack;
  if (!active || !ack || ack.id !== active.id) return;
  if (ack.error) {
    clearTimeout(timer); show(ack.error,true); return;
  }
  if (ack.offset === active.file.size) {
    clearTimeout(timer); active = null; show("Izvirnik je prenesen.");
  } else if (ack.offset > active.offset || (ack.restart && active.offset > 0)) {
    active.offset = ack.offset;
    read(active);
  }
});
message("componentReady",{apiVersion:1});
message("setFrameHeight",{height:88});
</script>
</body></html>"""


def _sprejmi_del(delcek):
    """Zaporedni prenos s potrditvami. Ponovljeni del se nikoli ne pripiše dvakrat."""
    stanje = st.session_state
    if not isinstance(delcek, dict):
        return None, False
    uid = delcek.get("id")
    if not isinstance(uid, str) or not uid or len(uid) > 80:
        return None, False
    if uid == stanje.zadnja_kamera:
        return {"id": uid, "offset": stanje.zadnja_velikost}, False
    try:
        velikost = int(delcek["size"])
        odmik = int(delcek["offset"])
        if not (0 <= odmik < velikost <= MEJA_KAMERE):
            raise ValueError
        if not stanje.prenos or uid != stanje.prenos["id"]:
            if odmik:
                return {"id": uid, "offset": 0, "restart": True}, False
            stanje.prenos = dict(id=uid, velikost=velikost, tok=io.BytesIO())
        tok = stanje.prenos["tok"]
        if velikost != stanje.prenos["velikost"]:
            raise ValueError
        if odmik == tok.tell():
            if len(delcek["data"]) > (VELIKOST_DELA * 4 // 3) + 4:
                raise ValueError
            kos = base64.b64decode(delcek["data"], validate=True)
            if len(kos) != min(velikost - odmik, VELIKOST_DELA):
                raise ValueError
            tok.write(kos)
        odgovor = {"id": uid, "offset": tok.tell(), "restart": odmik > tok.tell()}
        if tok.tell() < velikost:
            return odgovor, False
        stanje.stevec_kamere += 1
        ime = os.path.basename(str(delcek.get("name") or "fotografija.jpg"))
        stanje.kamera_slike["k_" + uid] = (f"Kamera {stanje.stevec_kamere} · {ime}", tok.getvalue())
        stanje.zadnja_kamera, stanje.zadnja_velikost = uid, velikost
        stanje.prenos = None
        return odgovor, True
    except (ValueError, KeyError, TypeError):
        return {"id": uid, "error": "Neveljaven del fotografije. Ponovite prenos."}, False


@st.fragment
def _kamera():
    # Med prenosom se osvežuje samo komponenta, brez ponovne analize slik.
    odgovor, koncano = _sprejmi_del(st.session_state.get("wsp_kamera"))
    _pridobi_komponento_kamere()(
        ack=odgovor, chunk_size=VELIKOST_DELA, limit=MEJA_KAMERE, key="wsp_kamera"
    )
    if koncano:
        st.rerun()


@st.cache_resource
def _pridobi_komponento_kamere():
    kamera_mapa = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_kamera_komponenta")
    os.makedirs(kamera_mapa, exist_ok=True)
    index_pot = os.path.join(kamera_mapa, "index.html")
    obstojece = ""
    if os.path.exists(index_pot):
        with open(index_pot, "r", encoding="utf-8") as f:
            obstojece = f.read()
    if obstojece != HTML_KODA_KAMERE:
        with open(index_pot, "w", encoding="utf-8") as f:
            f.write(HTML_KODA_KAMERE)
    return components.declare_component("nativna_kamera", path=kamera_mapa)


@st.cache_data(max_entries=2, show_spinner=False)
def _ustvari_excel_bajte(tabela_df):
    """Ustvari urejeno Excel datoteko s samodejnimi širinami stolpcev, filtrom in zamrznjeno glavo."""
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        tabela_df.to_excel(writer, index=False, sheet_name="Rezultati")
        ws = writer.sheets["Rezultati"]

        ws.freeze_panes = "A2"
        if ws.max_row >= 1 and ws.max_column >= 1:
            ws.auto_filter.ref = ws.dimensions

        polnilo_glave = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        pisava_glave = Font(bold=True, color="FFFFFF")
        poravnava_glave = Alignment(horizontal="center", vertical="center")

        for col_idx, stolpec in enumerate(tabela_df.columns, start=1):
            celica_glave = ws.cell(row=1, column=col_idx)
            celica_glave.fill = polnilo_glave
            celica_glave.font = pisava_glave
            celica_glave.alignment = poravnava_glave

            max_dolzina = len(str(stolpec))
            for row_idx in range(2, ws.max_row + 1):
                celica = ws.cell(row=row_idx, column=col_idx)
                vrednost = celica.value
                if isinstance(vrednost, str):
                    celica.data_type = "s"  # Imena in viri so besedilo, tudi ob začetnem enačaju.
                if vrednost is not None:
                    max_dolzina = max(max_dolzina, len(str(vrednost)))
                    if stolpec == "Število odtisov" and isinstance(vrednost, (int, float)):
                        celica.number_format = "0"
                    elif stolpec in DECIMALNI and isinstance(vrednost, (int, float)):
                        celica.number_format = "0.00"

            crka = get_column_letter(col_idx)
            ws.column_dimensions[crka].width = min(max(max_dolzina + 4, 12), 42)

    return excel_buffer.getvalue()


BESEDILO = {"Ime lističa", "Umerjanje", "Izrez", "Vir"}
DECIMALNI = {
    "Odtisi / cm²",
    "Pokritost (%)",
    "Daljša (mm)",
    "Krajša (mm)",
    "Površina (cm²)",
    "Izvirna ločljivost (px/mm)",
    "Daljša (px/mm)",
    "Krajša (px/mm)",
}

# Oblika: (privzeta vrednost, minimum, maksimum, korak)
PRIVZETI_PARAMETRI_LETA = {
    "Višina leta (m)": (3.0, 0.0, 200.0, 0.5),
    "Hitrost leta (m/s)": (5.0, 0.0, 50.0, 0.5),
    "Poraba škropiva (L/ha)": (20.0, 0.0, 500.0, 1.0),
    "Velikost kapljic šob (μm)": (150.0, 10.0, 2000.0, 10.0),
    "Hitrost vetra (m/s)": (1.5, 0.0, 40.0, 0.5),
    "Temperatura (°C)": (20.0, -20.0, 60.0, 0.5),
    "Relativna vlažnost (%)": (60.0, 0.0, 100.0, 1.0),
}


def _zacetno_stanje():
    stanje = st.session_state
    for kljuc, vrednost in {
        "kamera_slike": {},
        "stevec_kamere": 0,
        "zadnja_kamera": None,
        "prenos": None,
        "viri": {},
        "zaporedna": 0,
        "izbran": None,
        "trenutni_vir": None,
        "rgb": None,
        "zadnji_izrez": None,
        "tabela": pd.DataFrame(),
        "verzija": 0,
        "shranjeno": {},
        "podatki_analize": None,
        "novo_ime": 0,
    }.items():
        if kljuc not in stanje:
            stanje[kljuc] = vrednost


def _rgb(uid, viri):
    """En dekodiran vir na sejo, tudi če je v njem več deset izrezov."""
    stanje = st.session_state
    if stanje.trenutni_vir != uid:
        stanje.rgb, stanje.trenutni_vir, stanje.zadnji_izrez = None, None, None
        vir = viri[uid][1]
        bajti = vir if isinstance(vir, bytes) else vir.getvalue()
        stanje.rgb = nalozi_sliko_rgb(uid, bajti)
        stanje.trenutni_vir = uid
    return stanje.rgb


def _dodaj(uid, najdba=None, celota=False):
    stanje = st.session_state
    stanje.zaporedna += 1
    st_l = stanje.zaporedna
    if najdba is not None:
        pts = najdba["oglisca"]
    else:
        a, b = (0.0, 1.0) if celota else (0.3, 0.7)
        pts = [[a, a], [b, a], [b, b], [a, b]]
    stanje.viri[uid]["listici"].append(
        dict(
            st=st_l,
            ime=str(st_l),
            vir=uid,
            najdba=najdba,
            avto=najdba is not None,
            zacetek=pts,
            oglisca=pts,
            nacin=None,
            daljsa=False,
            obc=75,
            reset=0,
            vkljucen=True,
            velikost=najdba["velikost"] if najdba else None,
        )
    )
    return st_l


def _odkrij(viri):
    stanje = st.session_state
    for uid in list(stanje.viri):
        if uid not in viri:
            del stanje.viri[uid]
            if uid == stanje.trenutni_vir:
                stanje.rgb, stanje.trenutni_vir, stanje.zadnji_izrez = None, None, None
            stanje.podatki_analize = None
    for uid, (ime, _) in viri.items():
        if uid in stanje.viri:
            continue
        vir = dict(ime=ime, listici=[], opozorilo=None)
        try:
            with st.spinner(f"Iščem lističe · {ime}"):
                najdbe, vir["opozorilo"] = poisci_listice(_rgb(uid, viri))
            stanje.viri[uid] = vir
            for najdba in najdbe:
                _dodaj(uid, najdba)
            if not najdbe:
                _dodaj(uid, celota=True)
            if uid.startswith("k_"):
                stanje.izbran = vir["listici"][0]["st"]
        except Exception as exc:
            vir["opozorilo"] = f"Slike ni mogoče prebrati ({exc})."
            stanje.viri[uid] = vir
    for vir in stanje.viri.values():
        if vir["opozorilo"]:
            st.warning(f"{vir['ime']} · {vir['opozorilo']}")


def _podpis_izreza(listic):
    return (
        listic["vir"],
        listic["st"],
        ("avto" if listic["avto"] else tuple(map(tuple, listic["oglisca"]))),
    )


def _nacin(listic):
    if listic["nacin"] is not None:
        return listic["nacin"]
    if listic["velikost"] and je_standardni(*listic["velikost"]):
        return "standard"
    return "poljubno"


def _podpis(listic):
    nacin = _nacin(listic)
    return (
        _podpis_izreza(listic),
        nacin,
        listic["daljsa"] if nacin == "sirina" else False,
        listic["obc"] if nacin == "poljubno" else 75,
    )


def _izrez(listic, viri):
    stanje = st.session_state
    kljuc = _podpis_izreza(listic)
    if stanje.zadnji_izrez is None or stanje.zadnji_izrez[0] != kljuc:
        stanje.zadnji_izrez = None
        rgb = _rgb(listic["vir"], viri)
        if listic["avto"]:
            izvirnik, pts, pregled = izrezi_najdbo(rgb, listic["najdba"])
            listic["zacetek"] = pts
        else:
            izvirnik, pregled = izrezi_listic_rocno(rgb, listic["oglisca"]), None
        listic["velikost"] = izvirnik.shape[:2]
        stanje.zadnji_izrez = kljuc, izvirnik, pregled
    return stanje.zadnji_izrez[1:]


def _analiza(listic, viri):
    """Ista trenutna nastavitev ne glede na način shranjevanja. Hranimo en rezultat."""
    stanje = st.session_state
    izvirnik, _ = _izrez(listic, viri)
    podpis = _podpis(listic)
    if stanje.podatki_analize is None or stanje.podatki_analize[0] != podpis:
        stanje.podatki_analize = None
        stanje.podatki_analize = podpis, obdelaj_listic(izvirnik, *podpis[1:])
    return stanje.podatki_analize[1]


def _vrstica(listic, rezultat, parametri):
    _, _, u, stevilo, gostota, pokritost = rezultat
    nacin = _nacin(listic)
    opis = NACINI[nacin]
    if nacin == "sirina":
        opis += " · " + ("daljša" if listic["daljsa"] else "krajša")
    return {
        "Št.": listic["st"],
        "Ime lističa": listic["ime"],
        "Število odtisov": stevilo,
        "Odtisi / cm²": gostota,
        "Pokritost (%)": pokritost,
        "Daljša (mm)": u.daljsa_mm if u else None,
        "Krajša (mm)": u.krajsa_mm if u else None,
        "Površina (cm²)": u.povrsina_cm2 if u else None,
        "Izvirna ločljivost (px/mm)": u.izvirna_px_mm if u else None,
        "Daljša (px/mm)": u.izvirna_x if u else None,
        "Krajša (px/mm)": u.izvirna_y if u else None,
        "Umerjanje": opis,
        "Prag (µm)": 50 if u else None,
        "Občutljivost (%)": None if u else listic["obc"],
        "Izrez": "Samodejni" if listic["avto"] else "Ročni",
        "Vir": st.session_state.viri[listic["vir"]]["ime"],
        **parametri,
    }


def _shrani(vrstice):
    """Identiteta je številka, zato tudi enaki imeni nikoli ne prepišeta rezultatov."""
    if not vrstice:
        return
    stanje = st.session_state
    obstojeci = stanje.tabela.to_dict("records")
    nadomestne = {v["Št."]: v for v in vrstice}
    zapis = [nadomestne.pop(v.get("Št."), v) for v in obstojeci]
    zapis.extend(nadomestne.values())
    tabela = pd.DataFrame(zapis)
    for k in tabela:
        if k not in BESEDILO:
            tabela[k] = pd.to_numeric(tabela[k], errors="coerce")
    stanje.tabela = tabela.sort_values("Št.", kind="stable").reset_index(drop=True)
    stanje.verzija += 1


def _preimenuj(listic, novo):
    stanje = st.session_state
    novo = str(novo or "").strip() or str(listic["st"])
    if novo == listic["ime"]:
        return
    listic["ime"] = novo
    if not stanje.tabela.empty:
        stanje.tabela.loc[stanje.tabela["Št."] == listic["st"], "Ime lističa"] = novo
        stanje.verzija += 1
    stanje.novo_ime += 1


def _premik(stevilka):
    st.session_state.izbran = stevilka


def _nastavitev(listic, polje, kljuc):
    listic[polje] = st.session_state[kljuc]


def _vnos_imena(listic, kljuc):
    _preimenuj(listic, st.session_state[kljuc])


def _imena_in_izbor(vsi):
    stanje = st.session_state
    with st.expander("Uredi imena in izbor za paket"):
        st.caption(
            "Ime spremenite neposredno v celici. S kljukico izberete lističe za paketno analizo."
        )
        seznam = pd.DataFrame(
            [
                {
                    "Vključi": listic["vkljucen"],
                    "Št.": i,
                    "Ime lističa": listic["ime"],
                    "Vir": stanje.viri[listic["vir"]]["ime"],
                    "Način": NACINI[_nacin(listic)],
                    "Izrez": "Samodejni" if listic["avto"] else "Ročni",
                }
                for i, listic in vsi.items()
            ]
        )
        urejeno = st.data_editor(
            seznam,
            key=f"izbor_{stanje.novo_ime}",
            disabled=["Št.", "Vir", "Način", "Izrez"],
            hide_index=True,
            **_POLNA_SIRINA_KWARGS,
        )
        if not urejeno.equals(seznam):
            for vrstica in urejeno.to_dict("records"):
                listic = vsi[vrstica["Št."]]
                listic["vkljucen"] = bool(vrstica["Vključi"])
                _preimenuj(listic, vrstica["Ime lističa"])
            stanje.novo_ime += 1
            st.rerun()


def _izbira(vsi):
    stanje = st.session_state
    ids = list(vsi)
    if stanje.izbran not in vsi:
        stanje.izbran = ids[0]
    idx = ids.index(stanje.izbran)
    a, b, c = st.columns([6, 1, 1], vertical_alignment="bottom")

    def opis(i):
        listic = vsi[i]
        ime = "" if listic["ime"] == str(i) else f" · {listic['ime']}"
        return f"{i}{ime} — {stanje.viri[listic['vir']]['ime']}"

    opisi = {i: opis(i) for i in ids}
    a.selectbox(f"Izberi listič ({idx + 1}/{len(ids)})", ids, key="izbran", format_func=opisi.get)
    b.button(
        "←",
        help="Prejšnji listič",
        disabled=idx == 0,
        on_click=_premik,
        args=(ids[max(0, idx - 1)],),
        **_POLNA_SIRINA_KWARGS,
    )
    c.button(
        "→",
        help="Naslednji listič",
        disabled=idx == len(ids) - 1,
        on_click=_premik,
        args=(ids[min(len(ids) - 1, idx + 1)],),
        **_POLNA_SIRINA_KWARGS,
    )
    return vsi[stanje.izbran]


def _dodaj_rocno(uid):
    _premik(_dodaj(uid))


def _pregled(listic, viri):
    stanje = st.session_state
    uid = listic["vir"]
    vir = stanje.viri[uid]
    skupina = vir["listici"]
    with st.expander(f"Pregled skena · {vir['ime']} ({len(skupina)})", expanded=len(skupina) > 1):
        levi, desni = st.columns([3, 2])
        oznake = [(v["st"], v["zacetek"] if v["avto"] else v["oglisca"]) for v in skupina]
        levi.image(narisi_pregled(_rgb(uid, viri), oznake, listic["st"]), **_POLNA_SIRINA_KWARGS)
        desni.markdown(f"**Izbrani listič {listic['st']}** je označen z rdečo.")
        desni.caption(
            "Številke ostanejo enake tudi ob preimenovanju. Manjkajoči listič lahko dodate ročno. Odvečne izločite iz paketa v seznamu imen."
        )
        desni.button("Dodaj ročni izrez", on_click=_dodaj_rocno, args=(uid,))


def _rocni(listic, rgb):
    if st.button("Ponastavi oglišča"):
        listic["oglisca"] = listic["zacetek"]
        listic["reset"] += 1
    h, w = rgb.shape[:2]
    # Pri več lističih uporabimo bližnji pogled. Koordinate hranimo v izvirnem skenu.
    x0, y0, x1, y1 = 0, 0, w, h
    if listic["najdba"] and not st.checkbox("Urejaj na celotnem skenu", key=f"cela_{listic['st']}"):
        x, y, dx, dy = listic["najdba"]["okvir"]
        rob = max(25, int(0.20 * max(dx, dy)))
        x0, y0, x1, y1 = max(0, x - rob), max(0, y - rob), min(w, x + dx + rob), min(h, y + dy + rob)
    zacetek = np.array([x0, y0])
    velikost = np.array([x1 - x0 - 1, y1 - y0 - 1])
    mera = np.array([w - 1, h - 1])
    tocke = (np.array(listic["oglisca"]) * mera - zacetek) / velikost
    if np.min(tocke) < -1e-5 or np.max(tocke) > 1.00001:
        x0, y0, x1, y1 = 0, 0, w, h
        zacetek, velikost, tocke = np.zeros(2), mera, np.array(listic["oglisca"])
    kljuc = f"{listic['vir']}_{listic['st']}_{x0}_{y0}_{x1}_{y1}"
    oglisca = prikazi_rocni_izrez(
        rgb[y0:y1, x0:x1],
        tocke.tolist(),
        "izrez_" + kljuc,
        reset_version=listic["reset"],
        kljuc_slike=kljuc,
    )
    listic["oglisca"] = ((np.asarray(oglisca) * velikost + zacetek) / mera).round(9).tolist()


def _umerjanje(listic, slika):
    i = listic["st"]
    h, w = slika.shape[:2]
    razmerje = max(h, w) / min(h, w)
    verjetno = je_standardni(w, h)
    predlog = (
        "Verjetno standardni listič."
        if verjetno
        else "Razmerje odstopa od standardnega. Če poznate eno stranico, jo izberite spodaj."
    )
    st.caption(f"Izrez {max(h, w)} × {min(h, w)} px · razmerje {_fmt(razmerje)} · {predlog}")
    kljuc = f"umeritev_{i}_{listic['reset']}_{verjetno}"
    st.radio(
        "Umerjanje lističa",
        list(NACINI),
        format_func=NACINI.get,
        index=list(NACINI).index(_nacin(listic)),
        key=kljuc,
        on_change=_nastavitev,
        args=(listic, "nacin", kljuc),
    )
    nacin = _nacin(listic)
    if nacin == "sirina":
        kljuc = f"daljsa_{i}"
        st.checkbox(
            "26 mm je daljša stranica izreza",
            value=listic["daljsa"],
            key=kljuc,
            help="Vključite, če je listič prečno odrezan na manj kot 26 mm.",
            on_change=_nastavitev,
            args=(listic, "daljsa", kljuc),
        )
    if nacin == "poljubno":
        kljuc = f"obc_{i}"
        st.slider(
            "Občutljivost zaznave (%)",
            1,
            100,
            listic["obc"],
            key=kljuc,
            on_change=_nastavitev,
            args=(listic, "obc", kljuc),
        )
        st.caption("Brez znane mere ni mogoče določiti praga 50 µm, površine ali gostote odtisov.")
    elif nacin == "standard" and not verjetno:
        st.warning("Preverite izrez. Pri izbranem načinu bosta uporabljeni obe standardni meri.")
    if listic["nacin"] is not None and st.button("Ponovno uporabi samodejni predlog"):
        listic["nacin"] = None
        listic["reset"] += 1
        st.rerun()


def _fmt(v):
    return f"{v:.2f}".replace(".", ",")


OPOZORILO = (
    "Izvirna ločljivost je pod 20 px/mm. Odtis premera 50 µm meri manj kot eno slikovno "
    "piko v vsaj eni smeri. Zaznava najdrobnejših odtisov je lahko nezanesljiva. "
    "Fotografirajte od bliže, uvozite izvirno fotografijo iz galerije ali skenirajte "
    "pri vsaj 600 DPI. Povečava slike ne povrne izgubljenih podrobnosti."
)


def _meritve(u):
    if u:
        st.markdown(
            f"**{_fmt(u.daljsa_mm)} × {_fmt(u.krajsa_mm)} mm** · "
            f"površina **{_fmt(u.povrsina_cm2)} cm²**"
        )
        if u.nacin == "standard":
            st.caption("Uporabljeni sta nazivni meri standardnega lističa.")
        else:
            st.caption("Površina je izračunana iz veljavnih pikslov maske.")
        st.markdown(f"Izvirna ločljivost **{_fmt(u.izvirna_px_mm)} px/mm** · prag ≥ 50 µm")
        if u.nacin == "standard":
            st.caption(
                f"Po daljši stranici {_fmt(u.izvirna_x)}, po krajši {_fmt(u.izvirna_y)} px/mm. "
                "Za opozorilo velja manjša vrednost."
            )
        if u.izvirna_px_mm < MIN_PX_MM:
            st.warning(OPOZORILO)


def _paket(izbor, viri, parametri):
    stanje = st.session_state
    napredek = st.progress(0, text="Začenjam paketno analizo …")
    vrstice, napake, nizke, brez = [], [], [], []
    for idx, listic in enumerate(izbor, 1):
        try:
            zapis = _vrstica(listic, _analiza(listic, viri), parametri)
            vrstice.append(zapis)
            stanje.shranjeno[listic["st"]] = _podpis(listic)
            loc = zapis["Izvirna ločljivost (px/mm)"]
            if loc is None:
                brez.append(str(listic["st"]))
            elif loc < MIN_PX_MM:
                nizke.append(str(listic["st"]))
        except Exception as exc:
            napake.append(f"{listic['st']} ({listic['ime']}) · {exc}")
        napredek.progress(idx / len(izbor), text=f"Listič {idx} od {len(izbor)} · {listic['ime']}")
    napredek.empty()
    _shrani(vrstice)
    st.success(f"V preglednico shranjeno · {len(vrstice)} od {len(izbor)}")
    if nizke:
        st.warning("Lističi št. " + ", ".join(nizke) + ". " + OPOZORILO)
    if brez:
        st.info("Brez umerjanja so bili obdelani lističi št. " + ", ".join(brez) + ".")
    for opis in napake:
        st.error("Napaka pri obdelavi lističa " + opis)


def _listic(listic, viri, parametri):
    stanje = st.session_state
    i = listic["st"]
    uid = listic["vir"]
    _pregled(listic, viri)
    levo, desno = st.columns(2, vertical_alignment="bottom")
    ime_kljuc = f"ime_{i}_{stanje.novo_ime}"
    levo.text_input(
        "Ime lističa", listic["ime"], key=ime_kljuc, on_change=_vnos_imena, args=(listic, ime_kljuc)
    )
    if listic["najdba"]:
        avto = desno.toggle("Samodejni izrez", value=listic["avto"], key=f"avto_{i}")
        if avto != listic["avto"]:
            if not avto and not listic.get("ze_rocno"):
                listic["oglisca"] = listic["zacetek"]
                listic["ze_rocno"] = True
            listic["avto"] = avto
            listic["reset"] += 1
    if not listic["avto"]:
        _rocni(listic, _rgb(uid, viri))
    with st.spinner("Pripravljam izrez …"):
        izvirnik, pregled = _izrez(listic, viri)
    if pregled is not None:
        with st.expander("Preveri konturo samodejnega izreza"):
            st.image(pregled, **_POLNA_SIRINA_KWARGS)
    nastavitve, prikaz = st.columns([2, 3], gap="large")
    with nastavitve:
        _umerjanje(listic, izvirnik)
    with st.spinner("Analiziram odtise …"):
        rezultat = _analiza(listic, viri)
    slika, maska, u, stevilo, gostota, pokritost = rezultat
    with nastavitve:
        _meritve(u)
    with prikaz:
        st.markdown("**Pregled zaznanih odtisov**")
        prosojnost = st.number_input("Prosojnost označb (%)", 0, 100, 75, step=5, key="prosojnost")
        oznacena = obarvaj_kapljice_rdece(slika, maska, prosojnost)
        st.image(oznacena, **_POLNA_SIRINA_KWARGS)
        stolpci = st.columns(3 if u else 2)
        stolpci[0].metric("Vsi odtisi", str(stevilo))
        if u:
            stolpci[1].metric("Odtisi / cm²", _fmt(gostota))
        stolpci[-1].metric("Pokritost", f"{_fmt(pokritost)} %")
        ime = re.sub(r"[^\w. -]+", "_", listic["ime"]).strip(". ") or str(i)
        st.download_button(
            "Prenesi sliko z odtisi (.png)",
            data=pripravi_png_slike(_podpis(listic), prosojnost, oznacena),
            file_name=f"{ime}_analiza.png",
            mime="image/png",
        )
        if st.button("Shrani v preglednico", type="primary", **_POLNA_SIRINA_KWARGS):
            _shrani([_vrstica(listic, rezultat, parametri)])
            stanje.shranjeno[i] = _podpis(listic)
            st.toast(f"Shranjeno · {listic['ime']}")


def _rezultati(vsi):
    stanje = st.session_state
    if stanje.tabela.empty:
        return
    st.divider()
    st.subheader("Rezultati")
    spremenjeni = [
        str(i) for i in stanje.tabela["Št."] if i in vsi and stanje.shranjeno.get(i) != _podpis(vsi[i])
    ]
    if spremenjeni:
        st.warning(
            "Po spremembi izreza ali umerjanja ponovno shranite lističe št. "
            + ", ".join(spremenjeni)
            + ". Preglednica vsebuje zadnje shranjene meritve."
        )
    oblike = {k: st.column_config.NumberColumn(format="%.2f") for k in DECIMALNI}
    urejena = st.data_editor(
        stanje.tabela,
        num_rows="dynamic",
        hide_index=True,
        disabled=["Št."],
        column_config=oblike,
        key=f"rezultati_{stanje.verzija}",
        **_POLNA_SIRINA_KWARGS,
    )
    if not urejena.equals(stanje.tabela):
        stanje.tabela = urejena
        for vrstica in urejena.to_dict("records"):
            i, ime = vrstica["Št."], vrstica["Ime lističa"]
            if i in vsi:
                _preimenuj(vsi[i], ime if pd.notna(ime) else "")
        stanje.verzija += 1
        st.rerun()
    if not urejena.empty:
        st.download_button(
            "Izvozi v Excel (.xlsx)",
            data=_ustvari_excel_bajte(urejena),
            file_name="Analiza_listicev.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


_zacetno_stanje()
stanje = st.session_state
# --- DRSNO STRANSKO OKNO: PARAMETRI LETA ---
with st.sidebar:
    st.subheader("Parametri leta")
    vkljuci_parametre = st.toggle("Dodaj parametre leta v Excel", value=False)
    izbrani_parametri = {}

    if vkljuci_parametre:
        st.divider()
        for naziv, (privzeta, min_v, max_v, korak) in PRIVZETI_PARAMETRI_LETA.items():
            aktiven = st.checkbox(naziv, value=True, key=f"chk_{naziv}")
            if aktiven:
                izbrani_parametri[naziv] = st.number_input(
                    naziv,
                    min_value=float(min_v),
                    max_value=float(max_v),
                    value=float(privzeta),
                    step=float(korak),
                    key=f"val_{naziv}",
                    label_visibility="collapsed",
                )

st.title("Analiza škropilnih lističev")
galerija, kamera = st.columns([3, 2], gap="large")
with galerija:
    st.markdown("**Galerija ali datoteke**")
    nalozene = st.file_uploader(
        "Naloži slike ali skene z več lističi",
        type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff", "heic", "heif"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    st.caption("Naložite eno ali več izvirnih slik. Na skenu naj bo med lističi viden presledek.")
with kamera:
    st.markdown("**Fotografiranje**")
    _kamera()
    if stanje.kamera_slike and st.button("Počisti posnetke kamere"):
        stanje.kamera_slike.clear()
        st.rerun()

# Datoteka se prebere šele ob dekodiranju. Isti imeni ne povzročita prepisovanja.
viri = {"d_" + str(dat.file_id): (dat.name, dat) for dat in nalozene}
viri.update(stanje.kamera_slike)
_odkrij(viri)
vsi = {listic["st"]: listic for vir in stanje.viri.values() for listic in vir["listici"]}
if vsi:
    st.divider()
    st.subheader(f"Lističi · {len(vsi)}")
    _imena_in_izbor(vsi)
    izbrani = _izbira(vsi)
    try:
        _listic(izbrani, viri, izbrani_parametri)
    except (ValueError, OSError, cv2.error) as napaka:
        st.error(f"Izreza ni mogoče obdelati. Preverite oglišča in umerjanje ({napaka}).")
    izbor = [listic for listic in vsi.values() if listic["vkljucen"]]
    if len(vsi) > 1:
        st.divider()
        st.caption(
            "Za vsak listič veljajo njegovo ime, izrez in umerjanje. Za ves paket veljajo trenutno izbrani parametri leta. Lističi brez znane mere bodo brez gostote in praga 50 µm."
        )
        if st.button(
            f"Analiziraj in shrani vse ({len(izbor)})", disabled=not izbor, **_POLNA_SIRINA_KWARGS
        ):
            _paket(izbor, viri, izbrani_parametri)
_rezultati(vsi)
