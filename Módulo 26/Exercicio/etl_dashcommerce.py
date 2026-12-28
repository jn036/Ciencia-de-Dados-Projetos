#!/usr/bin/env python3
"""Pipeline reproduzível do DashCommerce: leitura, limpeza, validação, JOIN e exportação.

Uso:
    python etl_dashcommerce.py --input-dir . --output-dir ./saida

Requer pandas. Mantém todas as transações por meio de LEFT JOIN e registra
os problemas de cobertura cadastral em um relatório de qualidade.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

LOG = logging.getLogger("dashcommerce")
CUSTOMERS_FILE = "TB_CLIENTES_PROJETO_ECOMM.csv"
TRANSACTIONS_FILE = "TB_TRANSACOES_PROJETO_ECOMM.csv"


def read_source(path: Path) -> pd.DataFrame:
    """Lê CSV separado por ponto e vírgula como texto, preservando valores brutos."""
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de origem não encontrado: {path}")
    frame = pd.read_csv(path, sep=";", dtype="string", encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip()
    return frame


def parse_price(value: Any) -> float | None:
    """Converte números com vírgula decimal; aceita entradas com milhar comum."""
    if pd.isna(value):
        return None
    text = str(value).strip().replace("\u00a0", "").replace(" ", "")
    if not text:
        return None
    # Para casos com vírgula e ponto, o último separador é tratado como decimal.
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    else:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes em {label}: {missing}")


def clean_inputs(input_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    customers = read_source(input_dir / CUSTOMERS_FILE)
    transactions = read_source(input_dir / TRANSACTIONS_FILE)
    require_columns(customers, {"Id_client", "state_name", "First_name", "Gender", "Job_Title"}, "clientes")
    require_columns(transactions, {"id_client", "Category", "Price", "Card Type"}, "transações")

    # Padronização conservadora dos campos textuais: remove espaços periféricos;
    # mantém grafia/capitalização original e converte strings vazias em nulos.
    for frame in (customers, transactions):
        for column in frame.select_dtypes(include="string").columns:
            frame[column] = frame[column].str.strip().replace("", pd.NA)

    customers["Id_client"] = pd.to_numeric(customers["Id_client"], errors="coerce").astype("Int64")
    transactions["id_client"] = pd.to_numeric(transactions["id_client"], errors="coerce").astype("Int64")
    transactions["Price"] = transactions["Price"].map(parse_price).astype("Float64")

    if customers["Id_client"].isna().any():
        raise ValueError("Há IDs de cliente ausentes ou inválidos na tabela de clientes.")
    if transactions["id_client"].isna().any():
        raise ValueError("Há IDs de cliente ausentes ou inválidos nas transações.")
    if customers["Id_client"].duplicated().any():
        duplicates = customers.loc[customers["Id_client"].duplicated(keep=False), "Id_client"].tolist()
        raise ValueError(f"Chave de cliente duplicada; o JOIN poderia multiplicar vendas: {duplicates[:20]}")
    if transactions["Price"].isna().any():
        bad_count = int(transactions["Price"].isna().sum())
        raise ValueError(f"Existem {bad_count} preços vazios ou inválidos; revisar antes de exportar.")
    if (transactions["Price"] < 0).any():
        raise ValueError("Há preços negativos; revisar como possível erro de origem.")

    customer_ids = set(customers["Id_client"].dropna().astype(int))
    transaction_ids = set(transactions["id_client"].dropna().astype(int))
    unmatched = sorted(transaction_ids - customer_ids)
    customers_without_sales = sorted(customer_ids - transaction_ids)
    report: dict[str, Any] = {
        "clientes_linhas": int(len(customers)),
        "clientes_ids_distintos": int(customers["Id_client"].nunique()),
        "clientes_ids_duplicados": int(customers["Id_client"].duplicated().sum()),
        "transacoes_linhas": int(len(transactions)),
        "transacoes_ids_distintos": int(transactions["id_client"].nunique()),
        "transacoes_sem_cadastro_linhas": int((~transactions["id_client"].isin(customers["Id_client"])).sum()),
        "ids_transacao_sem_cadastro": unmatched,
        "ids_cliente_sem_transacao": customers_without_sales,
        "precos_invalidos_ou_ausentes": int(transactions["Price"].isna().sum()),
        "preco_total": round(float(transactions["Price"].sum()), 2),
        "moeda": "não informada na fonte",
        "observacao": "Cada linha da tabela de transações é tratada como uma transação; não há ID próprio de transação.",
    }
    return customers, transactions, report


def run_pipeline(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    customers, transactions, report = clean_inputs(input_dir)

    with sqlite3.connect(":memory:") as connection:
        transactions.to_sql("tb_transacoes", connection, index=False, if_exists="replace")
        customers.to_sql("tb_clientes", connection, index=False, if_exists="replace")
        query = """
        SELECT
            t.id_client AS ID_CLIENTE,
            t.Category AS CATEGORIA,
            t.Price AS VALOR_VENDA,
            t.[Card Type] AS TIPO_CARTAO,
            c.First_name AS NOME_CLIENTE,
            c.Gender AS GENERO,
            c.Job_Title AS PROFISSAO,
            c.state_name AS ESTADO
        FROM tb_transacoes AS t
        LEFT JOIN tb_clientes AS c
            ON t.id_client = c.Id_client
        ORDER BY t.id_client
        """
        consolidated = pd.read_sql_query(query, connection)

    # Controles de integridade após o JOIN. Não eliminamos nem imputamos registros órfãos.
    if len(consolidated) != len(transactions):
        raise AssertionError("O LEFT JOIN alterou a quantidade de transações.")
    if consolidated["VALOR_VENDA"].isna().any():
        raise AssertionError("Preço ausente no resultado consolidado.")
    if int(consolidated["NOME_CLIENTE"].isna().sum()) != report["transacoes_sem_cadastro_linhas"]:
        raise AssertionError("A contagem de perfis sem correspondência não confere.")

    csv_path = output_dir / "dados_ecommerce_final.csv"
    consolidated.to_csv(csv_path, index=False, encoding="utf-8-sig", decimal=",")
    report["linhas_resultado_join"] = int(len(consolidated))
    report["linhas_com_perfil_ausente_no_resultado"] = int(consolidated["NOME_CLIENTE"].isna().sum())
    report_path = output_dir / "relatorio_qualidade_dados.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("CSV consolidado: %s (%d linhas)", csv_path, len(consolidated))
    LOG.info("Relatório de qualidade: %s", report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path.cwd(), help="Pasta dos dois CSVs de origem")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(), help="Pasta de saída")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    report = run_pipeline(args.input_dir, args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
