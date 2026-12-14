"""
Quick database connection check.

Opens a connection with the engine from app/db/database.py, runs
"SELECT 1" and prints whether the connection worked.

Run with:  python test_postgres.py
"""

from app.db.database import engine

try:
    # Open a connection and run the simplest possible query
    with engine.connect() as connection:
        result = connection.exec_driver_sql("SELECT 1")
        print("Database connected successfully!")
        print("Result:", result.scalar())

except Exception as e:
    print("Database connection failed:")
    print(e)
