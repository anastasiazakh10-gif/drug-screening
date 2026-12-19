import os
import sys
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pubchempy as pcp
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Draw, FilterCatalog, RDConfig
import streamlit as st

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
try:
  import sascorer

  HAS_SASCORER = True
except Exception:
  HAS_SASCORER = False

st.set_page_config(
    page_title="Drug-likeness & Синтез Тьютор", page_icon="💊", layout="wide"
)
st.title(
    "💊 Симулятор разработки лекарств: ADMET, 3D-структура, синтез и экзамен"
)
st.markdown(
    "Комплексный тренажер для студентов: оценка биодоступности, модель"
    " BOILED-Egg, проверка токсичности (PAINS/Brenk), 3D-конформация и"
    " конструктор синтеза."
)

with st.sidebar:
  st.header("🧬 Памятка для студента")
  st.markdown(
      "**1. Модель «Вареное яйцо» (BOILED-Egg):**\n"
      "- **Желток:** молекула проникает в мозг (ГЭБ).\n"
      "- **Белок:** всасывается в кишечнике (таблетки).\n"
      "- **Серая зона:** не всасывается в ЖКТ.\n\n"
      "**2. Фильтры PAINS и Brenk:**\n"
      "Проверяют наличие токсичных или нестабильных химических групп."
  )
  st.divider()
  st.info(
      "**Сложность синтеза (SA Score):** от **1** (простая реакция) до **10**"
      " (сложный синтез)."
  )


def plot_boiled_egg(tpsa, logp, title):
  fig, ax = plt.subplots(figsize=(5.5, 4))
  ax.set_facecolor("#e8eaed")
  egg_white = patches.Ellipse(
      (71.0, 2.3),
      width=142.0,
      height=8.8,
      angle=0,
      facecolor="#ffffff",
      edgecolor="#b0b5bc",
      lw=1.5,
      label="Белок: Всасывание в ЖКТ",
  )
  egg_yolk = patches.Ellipse(
      (38.0, 3.2),
      width=76.0,
      height=5.2,
      angle=0,
      facecolor="#ffd54f",
      edgecolor="#ffb300",
      lw=1.5,
      label="Желток: Проникновение в мозг",
  )
  ax.add_patch(egg_white)
  ax.add_patch(egg_yolk)
  plot_tpsa = min(max(tpsa, -5), 195)
  plot_logp = min(max(logp, -3.5), 7.5)
  ax.scatter(
      [plot_tpsa],
      [plot_logp],
      color="#d32f2f",
      s=110,
      zorder=5,
      edgecolor="black",
      label=f"Молекула ({title[:15]})",
  )
  ax.set_xlim(-10, 200)
  ax.set_ylim(-4, 8)
  ax.set_xlabel("Полярная поверхность TPSA (Å²)", fontsize=9)
  ax.set_ylabel("Липофильность (LogP)", fontsize=9)
  ax.set_title("Модель BOILED-Egg (Прогноз всасывания)", fontsize=10)
  ax.grid(True, linestyle="--", alpha=0.4)
  ax.legend(loc="upper right", fontsize=7.5)
  plt.tight_layout()
  return fig


def plot_3d_molecule(mol):
  mol_3d = Chem.AddHs(mol)
  params = AllChem.ETKDGv3()
  params.randomSeed = 42
  if AllChem.EmbedMolecule(mol_3d, params) != 0:
    return None
  AllChem.MMFFOptimizeMolecule(mol_3d)
  conf = mol_3d.GetConformer()
  atom_colors = {
      "C": "#424242",
      "O": "#e53935",
      "N": "#1e88e5",
      "H": "#bdbdbd",
      "F": "#43a047",
      "Cl": "#2e7d32",
      "S": "#fdd835",
      "P": "#fb8c00",
  }
  xs, ys, zs, colors, texts, sizes = [], [], [], [], [], []
  for atom in mol_3d.GetAtoms():
    pos = conf.GetAtomPosition(atom.GetIdx())
    sym = atom.GetSymbol()
    xs.append(pos.x)
    ys.append(pos.y)
    zs.append(pos.z)
    colors.append(atom_colors.get(sym, "#8e24aa"))
    texts.append(f"{sym} (атом #{atom.GetIdx()})")
    sizes.append(6 if sym == "H" else 13)
  bond_x, bond_y, bond_z = [], [], []
  for bond in mol_3d.GetBonds():
    i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
    bond_x.extend([xs[i], xs[j], None])
    bond_y.extend([ys[i], ys[j], None])
    bond_z.extend([zs[i], zs[j], None])
  fig = go.Figure()
  fig.add_trace(
      go.Scatter3d(
          x=bond_x,
          y=bond_y,
          z=bond_z,
          mode="lines",
          line=dict(color="#757575", width=4),
          hoverinfo="none",
          showlegend=False,
      )
  )
  fig.add_trace(
      go.Scatter3d(
          x=xs,
          y=ys,
          z=zs,
          mode="markers",
          marker=dict(
              size=sizes, color=colors, line=dict(color="black", width=1)
          ),
          text=texts,
          hoverinfo="text",
          showlegend=False,
      )
  )
  fig.update_layout(
      margin=dict(l=0, r=0, t=0, b=0),
      height=320,
      scene=dict(
          xaxis=dict(visible=False),
          yaxis=dict(visible=False),
          zaxis=dict(visible=False),
      ),
  )
  return fig


def check_toxicity_alerts(mol):
  params = FilterCatalog.FilterCatalogParams()
  params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
  params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
  catalog = FilterCatalog.FilterCatalog(params)
  return [entry.GetDescription() for entry in catalog.GetMatches(mol)]

def evaluate_routes_educational(mw, logp, hbd, hba, tpsa, rot_bonds):
  routes = {}
  oral_problems = []
  if mw > 500:
    oral_problems.append(
        f"**Большой размер ({mw:.0f} Да > 500 Да):** не пройдет сквозь"
        " липидную мембрану клеток кишечника."
    )
  if logp > 5:
    oral_problems.append(
        f"**Не растворится в ЖКТ (LogP {logp:.2f} > 5):** слишком «жирная»"
        " молекула выведется транзитом."
    )
  elif logp < -0.5 and mw >= 100:
    oral_problems.append(
        f"**Не пройдет мембрану (LogP {logp:.2f} < -0.5):** слишком любит воду"
        " и отталкивается от жировой оболочки клеток."
    )
  if hbd > 5 or hba > 10 or tpsa > 140:
    oral_problems.append(
        f"**«Водяная шуба» (TPSA {tpsa:.0f} Å²):** избыток полярных групп"
        " удерживает воду и мешает входу в мембрану."
    )
  if rot_bonds > 10:
    oral_problems.append(
        f"**Избыточная гибкость ({rot_bonds} связей > 10):** быстро разрушается"
        " ферментами печени."
    )

  if not oral_problems:
    if mw < 100:
      routes["💊 Таблетки / Капсулы (ЖКТ)"] = (
          "success",
          "Подходит (Водный путь)",
          f"Масса ({mw:.1f} Да < 100 Да) позволяет молекуле пройти **между"
          " клетками** через водные поры (парацеллюлярный транспорт).",
      )
    else:
      routes["💊 Таблетки / Капсулы (ЖКТ)"] = (
          "success",
          "Идеально подходит",
          "Соблюден баланс: растворится в воде желудка и пройдет сквозь"
          " жировую мембрану клеток кишечника в кровь.",
      )
  else:
    routes["💊 Таблетки / Капсулы (ЖКТ)"] = (
        "error",
        "Не подходит (низкая биодоступность)",
        " ".join(oral_problems),
    )

  bbb_problems = []
  if mw > 400:
    bbb_problems.append(f"масса {mw:.0f} Да > 400 Да")
  if tpsa > 90:
    bbb_problems.append(
        f"TPSA {tpsa:.0f} Å² > 90 Å² (клетки сосудов мозга не пускают полярные"
        " молекулы)"
    )
  if not (1.0 <= logp <= 4.0):
    bbb_problems.append(f"LogP = {logp:.2f} (нужен коридор 1.0–4.0)")
  if hbd > 3:
    bbb_problems.append(f"много доноров H-связей ({hbd} > 3)")

  if not bbb_problems:
    routes["🧠 Доставка в мозг (Через ГЭБ)"] = (
        "success",
        "Проходит в мозг (ЦНС)",
        "Молекула компактна и умеренно липофильна — способна пройти плотный"
        " гематоэнцефалический барьер.",
    )
  else:
    routes["🧠 Доставка в мозг (Через ГЭБ)"] = (
        "warning",
        "Задерживается барьером мозга",
        f"ГЭБ не пропустит молекулу в нервную ткань: {'; '.join(bbb_problems)}.",
    )

  skin_problems = []
  if mw > 500:
    skin_problems.append(f"масса {mw:.0f} Да > 500 Да")
  if not (1.0 <= logp <= 4.0):
    skin_problems.append(
        f"LogP = {logp:.2f} (для кожи нужен баланс 1.0–4.0)"
    )
  if tpsa > 100:
    skin_problems.append(f"TPSA {tpsa:.0f} Å² > 100 Å²")

  if not skin_problems:
    routes["🩹 Лечебный пластырь (Кожа)"] = (
        "success",
        "Подходит для пластырей",
        "Медленно просочится сквозь роговой слой кожи в капилляры в обход"
        " желудка и печени.",
    )
  else:
    routes["🩹 Лечебный пластырь (Кожа)"] = (
        "warning",
        "Не пройдет через кожу",
        f"Роговой слой эпидермиса задержит молекулу: {'; '.join(skin_problems)}.",
    )

    if logp > 4.0:
    routes["💉 Внутривенно / Наноносители"] = (
        "warning",
        "Требуются наноносители (липосомы / мицеллы)",
        f"Вещество слишком гидрофобно (LogP = {logp:.2f} > 4.0) — в чистом виде"
        " оно не растворится в водной среде крови и может выпасть в осадок."
        " Для введения в вену его необходимо упаковать в **липосомы,"
        " полимерные мицеллы или циклодекстрины**.",
    )
  elif mw > 500 or tpsa > 140:
    routes["💉 Внутривенно / Инъекции"] = (
        "success",
        "Основной путь введения (в обход ЖКТ)",
        "Молекула хорошо растворяется в воде, но слишком крупная или полярная"
        " для таблеток. Внутривенное или подкожное введение обеспечивает 100%"
        " биодоступность в обход барьеров кишечника и печени.",
    )
  else:
    routes["💉 Внутривенно / Инъекции"] = (
        "info",
        "Резервный путь (для экстренной помощи)",
        "Вещество легко растворяется в крови, но поскольку оно отлично"
        " работает в виде таблеток, уколы применяют только когда нужен"
        " мгновенный эффект.",
    )

  return routes


def show_molecule_analysis(mol, title):
  st.divider()
  col1, col2 = st.columns([1.05, 1.45])
  with col1:
    st.subheader(f"Модель: {title}")
    v_tab1, v_tab2 = st.tabs(["📐 2D-формула", "🌐 3D-структура (вращать)"])
    with v_tab1:
      st.image(Draw.MolToImage(mol, size=(320, 320)))
    with v_tab2:
      fig_3d = plot_3d_molecule(mol)
      if fig_3d:
        st.plotly_chart(fig_3d, use_container_width=True)
        st.caption(
            "Зажмите левую кнопку мыши, чтобы покрутить молекулу в 3D."
        )
      else:
        st.info("3D-конформация недоступна для этой структуры.")

    if HAS_SASCORER:
      sa_score = sascorer.calculateScore(mol)
      if sa_score <= 4.0:
        st.success(
            f"🧪 **Сложность синтеза: {sa_score:.1f}/10** (легкий синтез)"
        )
      elif sa_score <= 6.5:
        st.warning(
            f"🧪 **Сложность синтеза: {sa_score:.1f}/10** (средний синтез)"
        )
      else:
        st.error(
            f"🧪 **Сложность синтеза: {sa_score:.1f}/10** (сложный синтез)"
        )

    alerts = check_toxicity_alerts(mol)
    if not alerts:
      st.success(
          "🛡️ **Фильтры токсичности (PAINS/Brenk):** опасных структурных"
          " фрагментов не обнаружено."
      )
    else:
      st.error(
          "☣️ **Тревога токсичности (PAINS/Brenk):** найдены нежелательные"
          f" фрагменты: {', '.join(set(alerts))}."
      )

  with col2:
    st.subheader("Физико-химический профиль и карта BOILED-Egg")
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)
    tpsa = Descriptors.TPSA(mol)
    rot_bonds = Descriptors.NumRotatableBonds(mol)

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Мол. масса (MW)",
        f"{mw:.1f} Да",
        delta="≤ 500" if mw <= 500 else "> 500",
        delta_color="normal" if mw <= 500 else "inverse",
    )
    m2.metric(
        "Липофильность (LogP)",
        f"{logp:.2f}",
        delta="≤ 5" if logp <= 5 else "> 5",
        delta_color="normal" if logp <= 5 else "inverse",
    )
    m3.metric(
        "Полярность (TPSA)",
        f"{tpsa:.1f} Å²",
        delta="≤ 140" if tpsa <= 140 else "> 140",
        delta_color="normal" if tpsa <= 140 else "inverse",
    )

    m4, m5, m6 = st.columns(3)
    m4.metric(
        "Доноры H-связей",
        f"{hbd}",
        delta="≤ 5" if hbd <= 5 else "> 5",
        delta_color="normal" if hbd <= 5 else "inverse",
    )
    m5.metric(
        "Акцепторы H-связей",
        f"{hba}",
        delta="≤ 10" if hba <= 10 else "> 10",
        delta_color="normal" if hba <= 10 else "inverse",
    )
    m6.metric(
        "Гибкость (связи)",
        f"{rot_bonds}",
        delta="≤ 10" if rot_bonds <= 10 else "> 10",
        delta_color="normal" if rot_bonds <= 10 else "inverse",
    )

    st.pyplot(plot_boiled_egg(tpsa, logp, title))

    st.subheader("🩺 Разбор путей введения для студента")
    routes = evaluate_routes_educational(mw, logp, hbd, hba, tpsa, rot_bonds)
    for route_name, (status_type, badge, explanation) in routes.items():
      with st.expander(
          f"{route_name} — {badge}", expanded=(status_type in ["success", "error"])
      ):
        if status_type == "success":
          st.success(explanation)
        elif status_type == "error":
          st.error(explanation)
        elif status_type == "warning":
          st.warning(explanation)
        else:
          st.info(explanation)

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 1. Поиск лекарства",
    "🧪 2. Своя формула (SMILES)",
    "🧬 3. Конструктор синтеза",
    "🎓 4. Экзамен для студента",
])

with tab1:
  drug_name = st.text_input(
      "Введите название препарата на английском и нажмите Enter:",
      value="Diazepam",
      key="drug_search",
  )
  st.caption(
      "Примеры: **Diazepam** (желток — мозг), **Aspirin** (белок — таблетки),"
      " **Vancomycin** (серая зона — уколы), **Curcumin** (тревога PAINS)."
  )
  if drug_name:
    with st.spinner(f"Ищу «{drug_name}» в базе PubChem..."):
      try:
        compounds = pcp.get_compounds(drug_name.strip(), "name")
        if compounds:
          mol_found = Chem.MolFromSmiles(compounds[0].isomeric_smiles)
          if mol_found:
            show_molecule_analysis(mol_found, drug_name.strip())
        else:
          st.error("❌ Препарат не найден.")
      except Exception:
        st.error("⚠️ Ошибка соединения с PubChem.")

with tab2:
  custom_smiles = st.text_input(
      "Вставьте химический код SMILES:",
      value="CC(=O)OC1=CC=CC=C1C(=O)O",
      key="smiles_input",
  )
  if custom_smiles:
    mol_custom = Chem.MolFromSmiles(custom_smiles.strip())
    if mol_custom:
      show_molecule_analysis(mol_custom, "Пользовательская структура")
    else:
      st.error("❌ Некорректная запись SMILES.")

with tab3:
  st.subheader("Сборка и модификация молекулы (Lead Optimization)")
  cores = {
      "Бензольное кольцо (ароматический каркас)": "c1ccccc1",
      "Салициловая кислота (основа аспирина)": "O=C(O)c1ccccc1O",
      "Пиридин (гетероцикл для нейропрепаратов)": "c1ccncc1",
      "Индол (каркас серотонина)": "c1ccc2[nH]ccc2c1",
      "Адамантан (каркас противовирусных)": "C1C2CC3CC1CC(C2)C3",
  }
  substituents = {
      "Без изменений (исходное ядро)": "",
      "+ Гидроксильная группа (-OH) — повышает растворимость": "O",
      "+ Атом фтора (-F) — защищает от ферментов печени": "F",
      "+ Нитрогруппа (-NO2) — вызовет тревогу токсичности!": "[N+](=O)[O-]",
      "+ Длинный жирный хвост (-C8H17) — резко повышает LogP": "CCCCCCCC",
      "+ Крупный пептидный фрагмент — имитация биопрепарата": (
          "NC(=O)C(CC1=CC=CC=C1)NC(=O)C(N)CC(=O)O"
      ),
  }
  c1, c2 = st.columns(2)
  with c1:
    selected_core = st.selectbox("Шаг 1. Базовый каркас:", list(cores.keys()))
  with c2:
    selected_sub = st.selectbox(
        "Шаг 2. Присоединяемая группа:", list(substituents.keys())
    )

  mol_before = Chem.MolFromSmiles(cores[selected_core])
  sub_smiles = substituents[selected_sub]
  if sub_smiles == "":
    mol_after = mol_before
  else:
    combo = Chem.CombineMols(mol_before, Chem.MolFromSmiles(sub_smiles))
    ed_mol = Chem.EditableMol(combo)
    attach_idx = 0
    for atom in mol_before.GetAtoms():
      if atom.GetSymbol() == "C" and atom.GetTotalNumHs() > 0:
        attach_idx = atom.GetIdx()
        break
    ed_mol.AddBond(
        attach_idx,
        mol_before.GetNumAtoms(),
        order=Chem.rdchem.BondType.SINGLE,
    )
    mol_after = ed_mol.GetMol()
    Chem.SanitizeMol(mol_after)

  st.divider()
  comp1, comp2, comp3 = st.columns(3)
  with comp1:
    st.image(
        Draw.MolToImage(mol_before, size=(240, 240)),
        caption="Было: Исходный каркас",
    )
    st.write(
        f"Масса: **{Descriptors.MolWt(mol_before):.1f} Да** | LogP:"
        f" **{Descriptors.MolLogP(mol_before):.2f}**"
    )
  with comp2:
    st.image(
        Draw.MolToImage(mol_after, size=(240, 240)),
        caption="Стало: Продукт реакции",
    )
    st.write(
        f"Масса: **{Descriptors.MolWt(mol_after):.1f} Да** | LogP:"
        f" **{Descriptors.MolLogP(mol_after):.2f}**"
    )
  with comp3:
    st.markdown("### 🏭 Вердикт по синтезу")
    mw_new = Descriptors.MolWt(mol_after)
    logp_new = Descriptors.MolLogP(mol_after)
    tpsa_new = Descriptors.TPSA(mol_after)
    sa_new = sascorer.calculateScore(mol_after) if HAS_SASCORER else 2.5
    alerts_new = check_toxicity_alerts(mol_after)

    if (
        mw_new <= 500
        and -0.5 <= logp_new <= 5
        and tpsa_new <= 140
        and sa_new <= 5.0
        and not alerts_new
    ):
      st.success(
          "✅ **Синтез целесообразен!** Отличный баланс свойств и низкая"
          f" сложность ({sa_new:.1f}/10)."
      )
    else:
      reasons = []
      if mw_new > 500:
        reasons.append("масса > 500 Да")
      if logp_new > 5:
        reasons.append(f"высокая жирность (LogP = {logp_new:.2f})")
      if logp_new < -0.5 and mw_new >= 100:
        reasons.append("слишком полярная")
      if tpsa_new > 140:
        reasons.append("TPSA > 140 Å²")
      if alerts_new:
        reasons.append(
            f"обнаружен токсичный фрагмент ({', '.join(set(alerts_new))})"
        )
      st.error(f"⚠️ **Синтез нецелесообразен:** {', '.join(reasons)}.")

  show_molecule_analysis(mol_after, "Модифицированный кандидат")

with tab4:
  st.subheader("🎓 Интерактивный тренажер: угадай путь введения лекарства")
  quiz_bank = [
      {
          "name": "Ванкомицин (гликопептидный антибиотик)",
          "smiles": (
              "CC1C(C(CC(O1)OC2C(C(C(OC2OC3=C4C=C5C=C3OC6=C(C=C(C=C6)C(C(C(=O)NC(C(=O)NC5C(=O)NC7C8=CC(=C(C=C8)O)C9=C(C=C(C=C9C(NC(=O)C(C(C1=CC(=C(O4)C=C1)Cl)O)NC7=O)C(=O)O)O)O)CC(=O)N)NC(=O)C(CC(C)C)NC)O)Cl)CO)O)O)(C)N)O"
          ),
          "correct": "Только внутривенно (инъекции)",
          "why": (
              "Масса ~1449 Да и огромный избыток полярных групп (TPSA > 500"
              " Å²): молекула физически не пройдет через стенку кишечника."
          ),
      },
      {
          "name": "Диазепам (транквилизатор для ЦНС)",
          "smiles": "CN1C(=O)CN=C(C2=C1C=CC(=C2)Cl)C3=CC=CC=C3",
          "correct": "Таблетки с проникновением в мозг (через ГЭБ)",
          "why": (
              "Компактная масса (~285 Да), низкая полярность (TPSA = 32.7 Å²) и"
              " LogP ≈ 2.8 — идеальное попадание в «желток» модели BOILED-Egg."
          ),
      },
      {
          "name": "Никотин (алкалоид)",
          "smiles": "CN1CCCC1C2=CN=CC=C2",
          "correct": "Трансдермальный пластырь (через кожу)",
          "why": (
              "Малая масса (162 Да), низкая TPSA (16 Å²) и умеренная"
              " липофильность (LogP ≈ 1.2) позволяют легко проникать через"
              " роговой слой кожи."
          ),
      },
      {
          "name": "Этанол (спирт)",
          "smiles": "CCO",
          "correct": (
              "Всасывается в ЖКТ по водному (парацеллюлярному) пути"
          ),
          "why": (
              "Сверхмалая масса (46 Да < 100 Да) позволяет молекуле"
              " проскакивать между клетками через водные поры."
          ),
      },
  ]

  if "quiz_idx" not in st.session_state:
    st.session_state.quiz_idx = 0

  if st.button("🔄 Следующая случайная молекула"):
    st.session_state.quiz_idx = (st.session_state.quiz_idx + 1) % len(quiz_bank)

  q = quiz_bank[st.session_state.quiz_idx]
  q_mol = Chem.MolFromSmiles(q["smiles"])

  qc1, qc2 = st.columns([1, 1.5])
  with qc1:
    st.image(
        Draw.MolToImage(q_mol, size=(280, 280)),
        caption="Структура загаданного вещества",
    )
  with qc2:
    st.markdown("**Исходные данные молекулы:**")
    st.write(f"- Молекулярная масса: **{Descriptors.MolWt(q_mol):.1f} Да**")
    st.write(f"- Липофильность (LogP): **{Descriptors.MolLogP(q_mol):.2f}**")
    st.write(
        f"- Полярная поверхность (TPSA): **{Descriptors.TPSA(q_mol):.1f} Å²**"
    )

    options = [
        "Таблетки с проникновением в мозг (через ГЭБ)",
        "Трансдермальный пластырь (через кожу)",
        "Только внутривенно (инъекции)",
        "Всасывается в ЖКТ по водному (парацеллюлярному) пути",
    ]
    user_ans = st.radio(
        "Выберите оптимальный путь введения:",
        options,
        key=f"radio_{st.session_state.quiz_idx}",
    )
    if st.button("✅ Проверить ответ", key=f"btn_{st.session_state.quiz_idx}"):
      if user_ans == q["correct"]:
        st.success(f"🎉 **Верно!** Это **{q['name']}**. {q['why']}")
      else:
        st.error(
            f"❌ **Не совсем.** Это **{q['name']}**. Правильный ответ:"
            f" **{q['correct']}**. {q['why']}"
        )
