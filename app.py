# Запуск: streamlit run app.py

import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from preprocessing import CAT_COLS, FEATURE_COLS, NUM_COLS, TARGET_COL, preprocess_raw

MODEL_PATH = "car_price_model.pkl"
TRAIN_DATA_PATH = "data/cars_train.csv"

st.set_page_config(page_title="Car Price Prediction", layout="wide")


@st.cache_resource
def load_model_bundle():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_train_data():
    return pd.read_csv(TRAIN_DATA_PATH)


def business_metric(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_pred - y_true) / y_true <= 0.1))


def render_eda(df_raw: pd.DataFrame):
    st.header("EDA по тренировочной выборке")
    st.write(f"Объектов: {df_raw.shape[0]}, признаков: {df_raw.shape[1]}")
    st.dataframe(df_raw.sample(min(10, len(df_raw)), random_state=42))

    df = preprocess_raw(df_raw)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Распределение цены")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(df_raw[TARGET_COL], bins=60, edgecolor="black")
        ax.set_xlabel("selling_price")
        ax.set_ylabel("count")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Среднее заметно больше медианы — есть дорогие выбросы")

        st.subheader("Цена по типу топлива")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df_raw, x="fuel", y=TARGET_COL, ax=ax)
        ax.set_yscale("log")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("У Diesel медиана цены выше, чем у Petrol, LPG/CNG дешевле и их меньше")

    with col2:
        st.subheader("Цена vs год выпуска")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(df_raw["year"], df_raw[TARGET_COL], alpha=0.15, s=8)
        ax.set_xlabel("year")
        ax.set_ylabel("selling_price")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Чем новее машина, тем в среднем больше цена")

        st.subheader("Корреляции числовых признаков")
        corr = df[NUM_COLS + [TARGET_COL]].corr()
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(
            corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            vmin=-1, vmax=1, square=True, ax=ax,
        )
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Сильнее всего с ценой коррелирует max_power (0.69)")

    st.subheader("Распределения категориальных признаков")
    cat_to_plot = ["fuel", "seller_type", "transmission", "owner"]
    fig, axes = plt.subplots(1, len(cat_to_plot), figsize=(18, 4))
    for ax, col in zip(axes, cat_to_plot):
        counts = df_raw[col].value_counts()
        ax.bar(range(len(counts)), counts.values)
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(counts.index, rotation=45, ha="right", fontsize=8)
        ax.set_title(col)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("В категориальных признаках виден дисбаланс классов")


def render_weights(bundle):
    st.header("Веса модели (Ridge)")

    coef = np.asarray(bundle["coef"], dtype=float)
    names = [n.split("__", 1)[-1] for n in bundle["feature_names"]]

    weights = (
        pd.DataFrame({"feature": names, "coef": coef})
        .assign(abs_coef=lambda d: d["coef"].abs())
        .sort_values("abs_coef", ascending=False)
    )

    top_n = st.slider("Сколько весов показать", 5, len(weights), 20)
    show = weights.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.35)))
    colors = ["tab:red" if c < 0 else "tab:blue" for c in show["coef"]]
    ax.barh(show["feature"], show["coef"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Коэффициент")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Числовые признаки стандартизованы, так что веса можно сравнивать по модулю. "
        "Самый важный — max_power, как и по корреляциям"
    )
    st.write(f"Intercept: {bundle['intercept']:,.0f}")


def get_category_options(bundle):
    ohe = (
        bundle["pipeline"]
        .named_steps["preprocess"]
        .named_transformers_["cat"]
        .named_steps["ohe"]
    )
    return dict(zip(CAT_COLS, [list(c) for c in ohe.categories_]))


def predict(bundle, df_raw: pd.DataFrame) -> pd.Series:
    df = preprocess_raw(df_raw)
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"В данных не хватает колонок: {missing}")
    preds = bundle["pipeline"].predict(df[FEATURE_COLS])
    return pd.Series(preds, index=df_raw.index, name="predicted_price")


def render_prediction(bundle):
    st.header("Предсказание цены")

    mode = st.radio(
        "Способ ввода данных", ["Загрузить CSV", "Ввести вручную"], horizontal=True
    )

    if mode == "Загрузить CSV":
        st.caption(
            "Ожидается CSV как cars_test.csv. Колонки name и torque игнорируются, "
            "по selling_price (если есть) посчитаем метрики"
        )
        uploaded = st.file_uploader("CSV-файл с объектами", type=["csv"])
        if uploaded is None:
            return
        try:
            df_input = pd.read_csv(uploaded)
            preds = predict(bundle, df_input)
        except Exception as e:
            st.error(f"Не удалось обработать файл: {e}")
            return

        result = df_input.copy()
        result["predicted_price"] = preds.round(0)
        st.write(f"Предсказано объектов: {len(result)}")
        st.dataframe(result.head(50))

        if TARGET_COL in df_input.columns and df_input[TARGET_COL].notna().all():
            from sklearn.metrics import mean_squared_error, r2_score

            y_true = df_input[TARGET_COL]
            c1, c2, c3 = st.columns(3)
            c1.metric("R^2", f"{r2_score(y_true, preds):.4f}")
            c2.metric("MSE", f"{mean_squared_error(y_true, preds):,.0f}")
            c3.metric("Business metric", f"{business_metric(y_true, preds):.4f}")

        st.download_button(
            "Скачать результаты (CSV)",
            result.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )

    else:
        options = get_category_options(bundle)
        with st.form("manual_input"):
            c1, c2, c3 = st.columns(3)
            with c1:
                year = st.number_input("Год выпуска", 1983, 2020, 2015)
                km_driven = st.number_input("Пробег, км", 0, 2_500_000, 70_000)
                seats = st.selectbox("Число мест", options["seats"])
            with c2:
                mileage = st.number_input("Mileage (kmpl)", 0.0, 50.0, 19.0)
                engine = st.number_input("Объём двигателя (CC)", 600, 4000, 1200)
                max_power = st.number_input("Макс. мощность (bhp)", 0.0, 500.0, 85.0)
            with c3:
                fuel = st.selectbox("Топливо", options["fuel"])
                seller_type = st.selectbox("Тип продавца", options["seller_type"])
                transmission = st.selectbox("Коробка передач", options["transmission"])
                owner = st.selectbox("Владелец", options["owner"])
            submitted = st.form_submit_button("Предсказать")

        if submitted:
            row = pd.DataFrame(
                [
                    {
                        "year": year,
                        "km_driven": km_driven,
                        "mileage": mileage,
                        "engine": engine,
                        "max_power": max_power,
                        "seats": seats,
                        "fuel": fuel,
                        "seller_type": seller_type,
                        "transmission": transmission,
                        "owner": owner,
                    }
                ]
            )
            price = predict(bundle, row).iloc[0]
            st.write(f"Предсказанная цена: **{price:,.0f}**")


def main():
    st.title("Предсказание стоимости автомобилей")

    try:
        bundle = load_model_bundle()
    except FileNotFoundError:
        st.error(f"Не найден {MODEL_PATH}. Сначала запустите: python train_model.py")
        return

    with st.sidebar:
        st.header("О модели")
        m = bundle["metrics"]
        st.write("Ridge + OneHot + StandardScaler")
        st.write(f"alpha = {bundle['best_alpha']:.2f}")
        st.write(f"R^2 test: {m['r2_test']:.4f}")
        st.write(f"Business metric test: {m['business_test']:.4f}")

    tab_eda, tab_weights, tab_predict = st.tabs(["EDA", "Веса модели", "Предсказание"])

    with tab_eda:
        try:
            render_eda(load_train_data())
        except FileNotFoundError:
            st.error(f"Не найден файл данных {TRAIN_DATA_PATH}")

    with tab_weights:
        render_weights(bundle)

    with tab_predict:
        render_prediction(bundle)


if __name__ == "__main__":
    main()
