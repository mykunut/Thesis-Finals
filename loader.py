import io
import re
import zipfile

import numpy as np
import pandas as pd


def is_excel(data):
    # Checks the content, so an Excel file renamed to .csv is still detected.
    if not data.startswith(b"PK"):
        return False
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return "xl/workbook.xml" in z.namelist()


def forecast(df, days):
    # Seasonal naive: same weekday from the last 7 calendar days.
    series = df.set_index("date")["ridership"]
    last = series.index.max()
    week = series.reindex(pd.date_range(end=last, periods=7))
    future = pd.date_range(last + pd.Timedelta(days=1), periods=days)
    return pd.DataFrame({"date": future, "forecast": week.to_numpy()[:days]})


MONTHS = ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december"]


def monthly_to_daily(table, year=None):
    # One row per day of month, one column per month (the MRT-3 layout).
    for i in range(min(30, len(table))):
        names = [str(v).strip().lower() for v in table.iloc[i]]
        if "date" in names and all(m in names for m in MONTHS):
            break
    else:
        return None
    body = table.iloc[i + 1:]
    day = pd.to_numeric(body.iloc[:, names.index("date")], errors="coerce")
    if year is None:
        if "year" not in names:
            return None
        years = pd.to_numeric(body.iloc[:, names.index("year")], errors="coerce")
    else:
        years = pd.Series(year, index=body.index)
    parts = []
    for month, name in enumerate(MONTHS, start=1):
        values = body.iloc[:, names.index(name)].astype(str).str.replace(",", "")
        part = pd.DataFrame({"year": years, "month": month, "day": day,
                             "ridership": pd.to_numeric(values, errors="coerce")})
        parts.append(part[part["day"].between(1, 31) & part["year"].notna()])
    df = pd.concat(parts)
    # Invalid dates such as February 30 become NaT and are removed.
    df["date"] = pd.to_datetime(df[["year", "month", "day"]], errors="coerce")
    return df.dropna(subset=["date"])[["date", "ridership"]]


def load_monthly(data):
    if is_excel(data):
        book = pd.ExcelFile(io.BytesIO(data), engine="openpyxl")
        parts = []
        for sheet in book.sheet_names:
            match = re.fullmatch(r"DAILY\s+(\d{4})", sheet.strip(), re.IGNORECASE)
            if match:
                part = monthly_to_daily(book.parse(sheet, header=None),
                                        int(match.group(1)))
                if part is not None:
                    parts.append(part)
        if not parts:
            return None
        df = pd.concat(parts)
    else:
        df = monthly_to_daily(load_csv(data))
        if df is None:
            return None
    df = df.sort_values("date").drop_duplicates("date", keep="last")
    # Remove the empty filler days before the first and after the last record.
    recorded = df.loc[df["ridership"] > 0, "date"]
    df = df[df["date"].between(recorded.min(), recorded.max())]
    # Blank or text cells inside the period are days with no recorded riders.
    return df.fillna({"ridership": 0})


def load_csv(data):
    try:
        return pd.read_csv(io.BytesIO(data), header=None, encoding="utf-8-sig",
                           dtype=str)
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(data), header=None, encoding="cp1252",
                           dtype=str)
