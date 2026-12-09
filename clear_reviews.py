import sqlite3

conn = sqlite3.connect("users.db")
cursor = conn.cursor()
cursor.execute("DELETE FROM reviews")
conn.commit()
conn.close()

print("Reviews table cleared.")