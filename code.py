import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, month, year, dayofweek, sum, avg

# --- 0. Configurações Globais e Inicialização ---
# Simulação de um grande volume de dados.
NUM_RECORDS = 1000000  # 1 milhão de registros para simular Big Data

print(f"--- Iniciando Projeto: Pipeline ETL com PySpark ---")
print(f"Simulando {NUM_RECORDS:,} registros de vendas.")

# Inicializar a sessão do Spark. É o ponto de entrada para qualquer aplicação PySpark.
spark = SparkSession.builder \
    .appName("ETLPipelineKPIs") \
    .getOrCreate()

# --- 1. ETAPA DE EXTRAÇÃO: Gerando e Carregando Dados Fictícios ---
print("\n1. Extração: Gerando dados fictícios...")

# Gerar dados de vendas com pandas
np.random.seed(42) # Para reprodutibilidade
data = {
    'order_id': range(1, NUM_RECORDS + 1),
    'customer_id': np.random.randint(1000, 50000, size=NUM_RECORDS),
    'product_id': np.random.randint(1, 101, size=NUM_RECORDS),
    'order_date': pd.to_datetime(pd.Series(pd.date_range('2022-01-01', periods=NUM_RECORDS, freq='H')).dt.strftime('%Y-%m-%d')),
    'quantity': np.random.randint(1, 10, size=NUM_RECORDS),
    'price': np.round(np.random.uniform(10, 500, size=NUM_RECORDS), 2),
    'region': np.random.choice(['Norte', 'Sul', 'Leste', 'Oeste'], size=NUM_RECORDS)
}

# Criar um DataFrame pandas com os dados gerados
sales_df = pd.DataFrame(data)

# Introduzir intencionalmente alguns valores nulos para simular dados sujos
sales_df.loc[sales_df.sample(frac=0.01).index, 'price'] = np.nan
sales_df.loc[sales_df.sample(frac=0.005).index, 'region'] = None

print("  - Dados fictícios gerados e carregados para o DataFrame Pandas.")
print("  - Exemplo de dados brutos (5 linhas):")
print(sales_df.head())

# Converter o DataFrame pandas para um Spark DataFrame
raw_spark_df = spark.createDataFrame(sales_df)
print("\n  - DataFrame Pandas convertido para Spark DataFrame.")
print(f"  - Esquema do Spark DataFrame (antes da transformação):")
raw_spark_df.printSchema()

# --- 2. ETAPA DE TRANSFORMAÇÃO: Limpando e Enriquecendo Dados ---
print("\n2. Transformação: Limpando e enriquecendo dados...")

# Remover linhas com valores nulos
clean_spark_df = raw_spark_df.dropna()
print(f"  - Linhas com valores nulos removidas. Total de {clean_spark_df.count():,} registros limpos.")

# Criar novas colunas (enriquecimento)
transformed_df = clean_spark_df.withColumn('total_price', col('price') * col('quantity'))
transformed_df = transformed_df.withColumn('year', year(col('order_date')))
transformed_df = transformed_df.withColumn('month', month(col('order_date')))
transformed_df = transformed_df.withColumn('day_of_week', dayofweek(col('order_date')))

print("  - Colunas 'total_price', 'year', 'month' e 'day_of_week' adicionadas.")
print("  - Exemplo de dados transformados (5 linhas):")
transformed_df.select('order_id', 'total_price', 'year', 'month', 'region').show(5)

# --- 3. ETAPA DE CARGA: Gerando KPIs e Relatórios de Análise ---
print("\n3. Carga: Gerando KPIs de negócio...")

# KPI 1: Total de Vendas Mensais
print("  - Calculando o Total de Vendas Mensais...")
monthly_sales = transformed_df.groupBy('year', 'month').agg(sum('total_price').alias('total_sales')).orderBy('year', 'month')
monthly_sales.show()

# KPI 2: Ticket Médio Mensal
print("  - Calculando o Ticket Médio Mensal...")
monthly_avg_ticket = transformed_df.groupBy('year', 'month').agg(avg('total_price').alias('average_ticket')).orderBy('year', 'month')
monthly_avg_ticket.show()

# KPI 3: Total de Vendas por Região
print("  - Calculando o Total de Vendas por Região...")
regional_sales = transformed_df.groupBy('region').agg(sum('total_price').alias('total_sales')).orderBy(col('total_sales').desc())
regional_sales.show()

# KPI 4: Top 10 Produtos por Vendas
print("  - Calculando o Top 10 Produtos por Vendas...")
top_products = transformed_df.groupBy('product_id').agg(sum('total_price').alias('total_sales')).orderBy(col('total_sales').desc()).limit(10)
top_products.show()

# Parar a sessão do Spark
spark.stop()
print("\n--- Pipeline ETL Concluído e Sessão Spark Encerrada. ---")
