from rnis.paths import CONFIG_PATH
import mysql.connector
import json
import logging

class DatabaseHandler:
    def __init__(self, config_path=str(CONFIG_PATH)):
        self.config_path = config_path
        self._load_config()
        self.conn = None
        self.cursor = None

    def _load_config(self):
        try:
            with open(self.config_path, 'r') as f:
                config = json.load(f)
                self.db_config = config.get("mysql", {})
        except Exception as e:
            print(f"Error loading config for DB: {e}")
            self.db_config = {}

    def connect(self):
        try:
            if not self.db_config:
                print("No MySQL configuration found.")
                return False
            
            self.conn = mysql.connector.connect(
                host=self.db_config.get("host", "localhost"),
                user=self.db_config.get("user", "root"),
                password=self.db_config.get("password", ""),
                database=self.db_config.get("database", "missingdata")
            )
            self.cursor = self.conn.cursor()
            return True
        except mysql.connector.Error as err:
            print(f"Error connecting to MySQL: {err}")
            return False

    def create_tables(self):
        if not self.conn:
            return
        
        try:
            # Table for Imputation Results (Phase 1 & Comparison)
            self.cursor.execute("""
                CREATE TABLE IF NOT EXISTS imputation_results (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    missing_percent FLOAT,
                    imputer_type VARCHAR(100),
                    imputer_name VARCHAR(100),
                    target_model VARCHAR(100),
                    rmse FLOAT,
                    mae FLOAT,
                    r2 FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Table for GA Optimization Summary (Phase 2)
            self.cursor.execute("""
                CREATE TABLE IF NOT EXISTS ga_optimization_summary (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    missing_percent FLOAT,
                    regressor_name VARCHAR(100),
                    baseline_rmse FLOAT,
                    neutro_rmse FLOAT,
                    improvement_pct FLOAT,
                    alpha FLOAT,
                    beta FLOAT,
                    gamma FLOAT,
                    generations INT,
                    sample_size INT,
                    time_seconds FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Schema Migration: Add target_model if not exists (for existing tables)
            try:
                self.cursor.execute("DESCRIBE imputation_results")
                columns = [col[0] for col in self.cursor.fetchall()]
                if "target_model" not in columns:
                    print("Migrating schema: Adding target_model column...")
                    self.cursor.execute("ALTER TABLE imputation_results ADD COLUMN target_model VARCHAR(100)")
            except Exception as e:
                print(f"Schema migration warning: {e}")

            self.conn.commit()
            print("Tables created/verified successfully.")
        except mysql.connector.Error as err:
            print(f"Error creating tables: {err}")

    def insert_imputation_result(self, miss_pct, imp_type, imp_name, target_model, rmse, mae, r2):
        if not self.conn:
            return
        try:
            query = """
                INSERT INTO imputation_results 
                (missing_percent, imputer_type, imputer_name, target_model, rmse, mae, r2)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """
            values = (miss_pct, imp_type, imp_name, target_model, rmse, mae, r2)
            self.cursor.execute(query, values)
            self.conn.commit()
        except mysql.connector.Error as err:
            print(f"Error inserting imputation result: {err}")

    def insert_ga_summary(self, miss_pct, regressor, base_rmse, neutro_rmse, imp_pct, alpha, beta, gamma, gens, sample, time_s):
        if not self.conn:
            return
        try:
            query = """
                INSERT INTO ga_optimization_summary
                (missing_percent, regressor_name, baseline_rmse, neutro_rmse, improvement_pct, 
                 alpha, beta, gamma, generations, sample_size, time_seconds)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
            values = (miss_pct, regressor, base_rmse, neutro_rmse, imp_pct, alpha, beta, gamma, gens, sample, time_s)
            self.cursor.execute(query, values)
            self.conn.commit()
        except mysql.connector.Error as err:
            print(f"Error inserting GA summary: {err}")

    def close(self):
        if self.cursor:
            self.cursor.close()
        if self.conn:
            self.conn.close()
