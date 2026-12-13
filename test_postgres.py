
from app.db.database import engine

try:
    with engine.connect() as connection:
        result = connection.exec_driver_sql("SELECT 1")
        print("Database connected successfully!")
        print("Result:", result.scalar())

except Exception as e:
    print("Database connection failed:")
    print(e)
