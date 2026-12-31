# Подключаем инструменты: чтение данных, загрузку из интернета и сайт
import json
import urllib.request
import numpy as np
import streamlit as st
from fastembed import TextEmbedding

# Адрес файла с Синодальным переводом
URL = "https://raw.githubusercontent.com/maatheusgois/bible/main/versions/ru/synodal.json"
# Модель, которая понимает смысл русского текста
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Настраиваем заголовок вкладки и показываем название
st.set_page_config(page_title="Поиск по Писанию", page_icon="📖")
st.title("Поиск по Писанию")


# Русские названия 66 книг по порядку
NAMES = """Бытие,Исход,Левит,Числа,Второзаконие,Иисус Навин,Судьи,Руфь,1 Царств,2 Царств,3 Царств,4 Царств,1 Паралипоменон,2 Паралипоменон,Ездра,Неемия,Есфирь,Иов,Псалтирь,Притчи,Екклесиаст,Песня Песней,Исаия,Иеремия,Плач Иеремии,Иезекииль,Даниил,Осия,Иоиль,Амос,Авдий,Иона,Михей,Наум,Аввакум,Софония,Аггей,Захария,Малахия,От Матфея,От Марка,От Луки,От Иоанна,Деяния,Иакова,1 Петра,2 Петра,1 Иоанна,2 Иоанна,3 Иоанна,Иуды,Римлянам,1 Коринфянам,2 Коринфянам,Галатам,Ефесянам,Филиппийцам,Колоссянам,1 Фессалоникийцам,2 Фессалоникийцам,1 Тимофею,2 Тимофею,Титу,Филимону,Евреям,Откровение""".split(",")
# Порядок тех же книг в файле: соборные послания там идут после посланий Павла
FILE_ORDER = NAMES[:44] + NAMES[51:65] + NAMES[44:51] + NAMES[65:]


# Скачиваем Библию один раз
@st.cache_resource(show_spinner="Загружаем текст Библии…")
def load_bible():
    # Открываем файл по адресу и читаем его
    with urllib.request.urlopen(URL) as response:
        bible = json.loads(response.read().decode("utf-8-sig"))
    # Если книг ровно 66, даём им русские названия
    if len(bible) == 66:
        for book, name in zip(bible, FILE_ORDER):
            book["name"] = name
    return bible


# Готовим поиск один раз и запоминаем для всех посетителей
@st.cache_resource(show_spinner="Первый запуск поиска: это может занять 10–20 минут…")
def prepare():
    # Берём загруженный текст
    bible = load_bible()

    # Здесь будут ссылки и тексты отрывков
    refs, texts = [], []
    # Перебираем книги
    for book in bible:
        # Перебираем главы, считая с первой
        for c, verses in enumerate(book["chapters"], start=1):
            # Добавляем каждый стих отдельно
            for v, verse in enumerate(verses, start=1):
                refs.append(f"{book.get('name', book.get('abbrev'))} {c}:{v}")
                texts.append(verse)
            # Добавляем отрывки по три стиха, чтобы ловить целую мысль
            for i in range(0, len(verses) - 2, 2):
                refs.append(f"{book.get('name', book.get('abbrev'))} {c}:{i + 1}–{i + 3}")
                texts.append(" ".join(verses[i:i + 3]))

    # Загружаем модель
    model = TextEmbedding(model_name=MODEL)
    # Создаём пустую таблицу для «смыслов» (384 числа на отрывок)
    vectors = np.zeros((len(texts), 384), dtype=np.float32)
    # Показываем полосу прогресса
    bar = st.progress(0.0)
    # Превращаем каждый отрывок в набор чисел
    for n, vector in enumerate(model.embed(texts, batch_size=32)):
        # Приводим числа к единой длине для честного сравнения
        vectors[n] = vector / np.linalg.norm(vector)
        # Обновляем полосу через каждые 500 отрывков
        if n % 500 == 0:
            bar.progress(n / len(texts))
    # Убираем полосу после окончания
    bar.empty()
    return refs, texts, vectors, model


# Выбор раздела: чтение открывается первым
mode = st.radio("Раздел", ["Читать", "Поиск"], horizontal=True)

if mode == "Читать":
    # Берём текст Библии
    bible = load_bible()
    # Выбираем книгу по номеру, показывая название
    b = st.selectbox("Книга", range(len(bible)), format_func=lambda i: bible[i].get("name", bible[i].get("abbrev")))
    # Выбираем главу этой книги
    c = st.selectbox("Глава", range(1, len(bible[b]["chapters"]) + 1))
    # Показываем стихи с номерами
    for v, verse in enumerate(bible[b]["chapters"][c - 1], start=1):
        st.write(f"**{v}** {verse}")
    # Проверка полноты: сколько книг и глав в базе
    with st.expander("Проверка: все ли книги на месте"):
        # Общий итог
        st.write(f"Книг: {len(bible)} из 66. Глав: {sum(len(x['chapters']) for x in bible)} из 1189.")
        # Таблица по каждой книге
        st.table([{"Книга": x.get("name", x.get("abbrev")), "Глав": len(x["chapters"]), "Стихов": sum(map(len, x["chapters"]))} for x in bible])
else:
    # Получаем готовые данные
    refs, texts, vectors, model = prepare()

    # Поле, куда посетитель пишет свой запрос
    query = st.text_input("Напишите мысль, идею или фразу", placeholder="Бог не оставит в трудную минуту")

    # Ищем, только если что-то написано
    if query.strip():
        # Превращаем запрос в числа
        q = next(iter(model.embed([query])))
        # Приводим к единой длине
        q = q / np.linalg.norm(q)
        # Считаем близость запроса к каждому отрывку
        scores = vectors @ q
        # Берём начала длинных слов запроса для поиска по словам
        stems = [w[:5] for w in query.lower().split() if len(w) > 3]
        # Немного повышаем отрывки, где есть эти слова
        if stems:
            scores = scores + np.array([0.1 * sum(s in t.lower() for s in stems) / len(stems) for t in texts])

        # Показываем 10 лучших мест
        for i in np.argsort(scores)[::-1][:10]:
            # Ссылка на место
            st.subheader(refs[i])
            # Текст из базы, без изменений
            st.write(texts[i])

# Напоминание для посетителей
st.caption("Синодальный перевод, 66 канонических книг. Сверяйте цитаты с печатной Библией.")
