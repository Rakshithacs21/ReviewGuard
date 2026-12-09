import sqlite3

conn = sqlite3.connect("users.db")
cursor = conn.cursor()

cursor.execute("SELECT id, full_name, username, email, created_at FROM users")
rows = cursor.fetchall()

print("=" * 70)
print("REGISTERED USERS (users.db)")
print("=" * 70)

for row in rows:
    print(f"ID: {row[0]} | Name: {row[1]} | Username: {row[2]} | Email: {row[3]} | Joined: {row[4]}")

print("=" * 70)
print(f"Total users: {len(rows)}")

conn.close()