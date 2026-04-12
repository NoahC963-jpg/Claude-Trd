import urllib.request
import urllib.error
import json

API_KEY    = "PKV255IZDENWLDO7D5T3POBEPN"
API_SECRET = "V3sK3jodQK6xy7EovGZQjWUbbdoRYyt2KzR4XcLhoMWxB"
BASE_URL   = "https://paper-api.alpaca.markets/v2"

def place_order(symbol, qty, side="buy", order_type="market", tif="day"):
    url  = f"{BASE_URL}/orders"
    body = json.dumps({
        "symbol":        symbol,
        "qty":           str(qty),
        "side":          side,
        "type":          order_type,
        "time_in_force": tif,
    }).encode("utf-8")

    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("APCA-API-KEY-ID",     API_KEY)
    req.add_header("APCA-API-SECRET-KEY", API_SECRET)
    req.add_header("Content-Type",        "application/json")

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            order = json.loads(resp.read().decode())
            print("Order placed successfully!")
            print(f"  Order ID : {order['id']}")
            print(f"  Symbol   : {order['symbol']}")
            print(f"  Qty      : {order['qty']}")
            print(f"  Side     : {order['side']}")
            print(f"  Type     : {order['type']}")
            print(f"  Status   : {order['status']}")
            return order
    except urllib.error.HTTPError as e:
        print(f"HTTP Error {e.code}: {e.read().decode()}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    place_order("AAPL", qty=1)
