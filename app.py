import streamlit as st
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw
import pubchempy as pcp

st.set_page_config(page_title="Drug-likeness Тьютор", page_icon="💊", layout="wide")

st.title("💊 Образовательный симулятор: путь таблетки в организме")
st.markdown(
    "Инструмент для студентов и разработчиков лекарств: оценивает молекулу по правилам **Липинского** и **Вебера** "
    "и простым языком объясняет, с какими барьерами организма она столкнется при приеме внутрь."
)

with st.sidebar:
    st.header("🧬 Как таблетка попадает в кровь?")
    st.markdown(
        "Чтобы таблетка подействовала, молекула должна пройти **3 главных барьера**:\n"
        "1. **Раствориться** в водной среде желудка и кишечника.\n"
        "2. **Просочиться** сквозь жировую (липидную) оболочку клеток кишечника.\n"
        "3. **Выжить в печени** и не разрушиться ферментами раньше времени."
    )
    st.divider()
    st.info(
        "**Критерии отбора:**\n"
        "- Масса (MW) ≤ 500 Да\n"
        "- Липофильность (LogP) ≤ 5\n"
        "- Доноры H-связей ≤ 5\n"
        "- Акцепторы H-связей ≤ 10\n"
        "- Полярная поверхность (TPSA) ≤ 140 Å²\n"
        "- Вращающиеся связи ≤ 10"
    )

def show_molecule_analysis(mol, title):
    st.divider()
    col1, col2 = st.columns([1, 1.4])

    with col1:
        st.subheader(f"Структура: {title}")
        img = Draw.MolToImage(mol, size=(360, 360))
        st.image(img, caption="2D-модель молекулы (сгенерировано в RDKit)")

    with col2:
        st.subheader("Физико-химический профиль")
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        tpsa = Descriptors.TPSA(mol)
        rot_bonds = Descriptors.NumRotatableBonds(mol)

        m1, m2, m3 = st.columns(3)
        m1.metric("Мол. масса (MW)", f"{mw:.1f} Да", delta="Норма ≤ 500" if mw <= 500 else "Слишком тяжелая", delta_color="normal" if mw <= 500 else "inverse")
        m2.metric("Липофильность (LogP)", f"{logp:.2f}", delta="Норма ≤ 5" if logp <= 5 else "Слишком жирная", delta_color="normal" if logp <= 5 else "inverse")
        m3.metric("Полярность (TPSA)", f"{tpsa:.1f} Å²", delta="Норма ≤ 140" if tpsa <= 140 else "Слишком полярная", delta_color="normal" if tpsa <= 140 else "inverse")

        m4, m5, m6 = st.columns(3)
        m4.metric("Доноры H-связей", f"{hbd}", delta="Норма ≤ 5" if hbd <= 5 else "Избыток", delta_color="normal" if hbd <= 5 else "inverse")
        m5.metric("Акцепторы H-связей", f"{hba}", delta="Норма ≤ 10" if hba <= 10 else "Избыток", delta_color="normal" if hba <= 10 else "inverse")
        m6.metric("Гибкость (связи)", f"{rot_bonds}", delta="Норма ≤ 10" if rot_bonds <= 10 else "Слишком гибкая", delta_color="normal" if rot_bonds <= 10 else "inverse")

        explanations = []

        if mw > 500:
            explanations.append(
                f"🧱 **Проблема размера (Масса {mw:.0f} Да > 500 Да):** Клетки стенки кишечника плотно прижаты друг к другу и покрыты жировой мембраной. "
                "Эта молекула слишком громоздкая — она физически не может просочиться сквозь мембрану в кровоток, как баскетбольный мяч не пройдет сквозь сетку рабицу."
            )

        if logp > 5:
            explanations.append(
                f"💧 **Проблема растворимости (LogP {logp:.2f} > 5):** Молекула слишком «жирная» (гидрофобная). "
                "Таблетка должна сначала раствориться в водной среде желудка и кишечника. Вещество с высоким LogP не растворится в воде, слипнется и выведется из организма транзитом, так и не дойдя до клеток."
            )
        elif logp < -0.5 and mw >= 100:
            explanations.append(
                f"🛢️ **Слишком любит воду (LogP {logp:.2f} < -0.5):** Молекула отлично растворяется в желудке, но совершенно не может проникнуть сквозь жировую (липидную) оболочку клеток кишечника, чтобы попасть в кровь."
            )

        if hbd > 5 or hba > 10 or tpsa > 140:
            explanations.append(
                f"🧲 **«Водяная шуба» (H-связи: {hbd}/{hba}, TPSA: {tpsa:.0f} Å²):** У молекулы слишком много полярных групп. "
                "В желудке к ним намертво прилипают молекулы воды (образуется гидратная оболочка). Чтобы пройти сквозь клеточную мембрану, молекуле нужно «сбросить» эту воду, но на это у организма не хватит энергии."
            )

        if rot_bonds > 10:
            explanations.append(
                f"🐍 **Слишком гибкая структура ({rot_bonds} вращающихся связей > 10):** Молекула постоянно изгибается, как длинная цепочка. "
                "Ей сложно принять компактную форму, чтобы проскочить через узкие поры мембраны, а в крови её быстро разрежут ферменты печени."
            )

        st.subheader("🩺 Физиологическое заключение для студента")
        if not explanations:
            if mw < 100:
                st.success(
                    "✅ **Отлично всасывается в кровь (особый механизм для малых молекул)!**\n\n"
                    f"🌊 **Парацеллюлярный (водный) путь:** Молекула настолько крошечная ({mw:.1f} Да < 100 Да), "
                    "что ей даже не нужно растворяться в жировой оболочке клеток. Она легко проскакивает в кровоток **между клетками** "
                    "через микроскопические водные поры (плотные контакты) вместе с током воды."
                )
            else:
                st.success(
                    "✅ **Подходит для выпуска в виде таблеток!**\n\n"
                    "У молекулы соблюден идеальный баланс: она достаточно полярная, чтобы раствориться в воде желудка, "
                    "и в то же время достаточно компактная и липофильная, чтобы пройти сквозь стенку кишечника прямо в кровь."
                )
        else:
            st.error("❌ **В виде обычной таблетки работать не будет (низкая биодоступность).**")
            for item in explanations:
                st.warning(item)
            st.info(
                "💡 **Решение для фармацевта:** такое вещество нужно вводить **внутривенно** (сразу в кровь в обход кишечника), "
                "либо упаковывать в специальные **липосомы / наночастицы**, либо химически модифицировать структуру."
            )

tab1, tab2 = st.tabs(["🔍 Поиск известного лекарства", "🧪 Проверка новой молекулы (SMILES)"])

with tab1:
    drug_name = st.text_input("Введите название препарата на английском и нажмите Enter:", value="Vancomycin", key="drug_search")
    st.caption("Примеры: **Aspirin**, **Ibuprofen**, **Paracetamol**, **Amoxicillin**, **Atorvastatin**, **Vancomycin**.")

    if drug_name:
        with st.spinner(f"Ищу «{drug_name}» в международной базе PubChem..."):
            try:
                compounds = pcp.get_compounds(drug_name.strip(), 'name')
                if compounds:
                    smiles = compounds[0].isomeric_smiles
                    mol_found = Chem.MolFromSmiles(smiles)
                    if mol_found:
                        show_molecule_analysis(mol_found, drug_name.strip())
                    else:
                        st.error("❌ Не удалось построить структуру для этой молекулы.")
                else:
                    st.error(f"❌ Препарат «{drug_name}» не найден. Проверьте правильность написания на английском.")
            except Exception:
                st.error("⚠️ Ошибка соединения с базой PubChem. Попробуйте нажать Enter еще раз.")

with tab2:
    custom_smiles = st.text_input(
        "Вставьте химический код SMILES (для новых, еще не синтезированных молекул):",
        value="CC(=O)OC1=CC=CC=C1C(=O)O",
        key="smiles_input"
    )
    if custom_smiles:
        mol_custom = Chem.MolFromSmiles(custom_smiles.strip())
        if mol_custom:
            show_molecule_analysis(mol_custom, "Исследуемый кандидат (SMILES)")
        else:
            st.error("❌ Некорректная запись SMILES.")

