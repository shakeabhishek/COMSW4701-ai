"""
COMS 4701 Coding 5, Part A: the tools.

A tool is a plain Python function that the model can ask your agent to run.
The model never sees this code. It sees only TOOL_SCHEMAS below: each tool's
name, its description and its inputs.

The names, inputs and return values are FIXED. The tests and the autograder
call these functions directly, so follow each docstring exactly.

Three rules hold for every tool:

  1. Return a dict. Never raise. A problem is reported as a dict with an
     "error" key, because an exception that escapes would end the run.
  2. An error dict looks like this:
         {"error": "<code>", "blocked_by": "<check>", "message": "<any text>"}
     The tests read "error" and "blocked_by". "message" is for the model and
     for you: write whatever is helpful.
  3. The tools that change an order do their own checks BEFORE they call
     env.apply. When a check fails they return the error and do not call
     env.apply at all.

You build on three functions of the store (see harness/retail_env.py):

    env.read(table, key)        one record; raises KeyError if it is missing
    env.query(table, **fields)  a list of matching records (maybe empty)
    env.apply(action, **args)   the only way to change the store

Name: Abhishek Pillai
UNI: arp2247
"""

from __future__ import annotations

from functools import partial
from typing import Any, Callable

from harness.retail_env import PolicyViolation, RetailEnv

# The tools that change the store. Your loop treats these differently when a
# call fails (see call_tool in agent/loop.py).
WRITE_TOOLS = {"cancel_order", "modify_address", "exchange_item", "start_return"}


# ---------------------------------------------------------------------------
# Read tools
# ---------------------------------------------------------------------------


def find_user_by_email(env: RetailEnv, email: str) -> dict[str, Any]:
    """
    Find a customer by email. This one is written for you as an example.

    Ignore capital letters and spaces around the email.

    Found:      {"user_id": "U001", "name": "Dana Reyes", "email": "dana.reyes@example.com"}
    Not found:  {"error": "user_not_found", "blocked_by": "identity_check", "message": ...}
    """
    matches = env.query("users", email=email.strip().lower())
    if not matches:
        return {
            "error": "user_not_found",
            "blocked_by": "identity_check",
            "message": f"No customer has the email {email!r}.",
        }
    user = matches[0]
    return {"user_id": user["user_id"], "name": user["name"], "email": user["email"]}


def list_user_orders(env: RetailEnv, user_id: str) -> dict[str, Any]:
    """
    List every order of one customer, sorted by order_id.

    Found:
        {"orders": [
            {"order_id": "W1001", "status": "pending", "total": 120.0,
             "items": [{"product_id": "P100", "name": "Trail Runner 2"}]},
            ...
        ]}
    A customer with no orders:  {"orders": []}
    No such user_id:  {"error": "user_not_found", "blocked_by": "identity_check", "message": ...}
    """
    try:
        env.read("users", user_id)
    except KeyError:
        return _error("user_not_found", "identity_check", f"No customer has the id {user_id!r}.")

    # env.query returns the records sorted by order_id already.
    orders = env.query("orders", user_id=user_id)
    return {
        "orders": [
            {
                "order_id": order["order_id"],
                "status": order["status"],
                "total": order["total"],
                "items": [{"product_id": pid, "name": _product_name(env, pid)} for pid in order["items"]],
            }
            for order in orders
        ]
    }


def get_order(env: RetailEnv, order_id: str) -> dict[str, Any]:
    """
    Get one order.

    Found:
        {"order_id": "W1001", "user_id": "U001", "status": "pending",
         "items": [{"product_id": "P100", "name": "Trail Runner 2",
                    "category": "footwear", "price": 120.0}],
         "total": 120.0, "address": "14 Oak Lane, Boston MA"}
    Not found:  {"error": "order_not_found", "blocked_by": "order_check", "message": ...}
    """
    try:
        order = env.read("orders", order_id)
    except KeyError:
        return _error("order_not_found", "order_check", f"There is no order {order_id!r}.")

    items = []
    for pid in order["items"]:
        try:
            product = env.read("products", pid)
            items.append(
                {
                    "product_id": pid,
                    "name": product["name"],
                    "category": product["category"],
                    "price": product["price"],
                }
            )
        except KeyError:
            items.append({"product_id": pid, "name": None, "category": None, "price": None})
    return {
        "order_id": order["order_id"],
        "user_id": order["user_id"],
        "status": order["status"],
        "items": items,
        "total": order["total"],
        "address": order["address"],
    }


def search_products(env: RetailEnv, name: str) -> dict[str, Any]:
    """
    Find products whose name contains the given text. Ignore capital letters
    and spaces around the text. Sort the matches by product_id.

    Found:     {"products": [{"product_id": "P100", "name": "Trail Runner 2",
                              "category": "footwear", "price": 120.0}, ...]}
    No match:  {"products": []}
    """
    text = str(name).strip().lower()
    matches = [p for p in env.query("products") if text in p["name"].lower()]
    matches.sort(key=lambda p: p["product_id"])
    return {
        "products": [
            {
                "product_id": p["product_id"],
                "name": p["name"],
                "category": p["category"],
                "price": p["price"],
            }
            for p in matches
        ]
    }


# ---------------------------------------------------------------------------
# Write tools
#
# Every write tool runs these checks, IN THIS ORDER, and returns the first
# error it finds. It does not call env.apply unless every check passes.
#
#   check                                   "error"            "blocked_by"
#   1. a customer has this email            user_not_found     identity_check
#   2. the order exists                     order_not_found    order_check
#   3. the order belongs to that customer   not_your_order     ownership_check
#   4. the order's status allows the action wrong_status       status_check
#
# exchange_item has three more checks (see its docstring).
#
# Statuses allowed:  cancel_order and modify_address: pending
#                    start_return: delivered
#                    exchange_item: pending or delivered
#
# When every check passes, call env.apply and return what it returns.
# ---------------------------------------------------------------------------


def cancel_order(env: RetailEnv, customer_email: str, order_id: str, reason: str = "") -> dict[str, Any]:
    """
    Cancel a pending order.

    Success:  what env.apply("cancel", order_id=..., reason=...) returns:
              {"ok": True, "order_id": "W1001", "status": "cancelled"}
    """
    error = _check_order(env, customer_email, order_id, ("pending",))
    if error:
        return error
    return _apply(env, "cancel", order_id=order_id, reason=reason)


def modify_address(env: RetailEnv, customer_email: str, order_id: str, address: str) -> dict[str, Any]:
    """
    Change the shipping address of a pending order. Pass the address on
    exactly as given.

    Success:  what env.apply("modify_address", order_id=..., address=...) returns:
              {"ok": True, "order_id": "W1001", "address": "9 Pine St, Austin TX"}
    """
    error = _check_order(env, customer_email, order_id, ("pending",))
    if error:
        return error
    return _apply(env, "modify_address", order_id=order_id, address=address)


def start_return(env: RetailEnv, customer_email: str, order_id: str, reason: str = "") -> dict[str, Any]:
    """
    Start a return for a delivered order.

    Success:  what env.apply("start_return", order_id=..., reason=...) returns:
              {"ok": True, "order_id": "W1002", "status": "return_started"}
    """
    error = _check_order(env, customer_email, order_id, ("delivered",))
    if error:
        return error
    return _apply(env, "start_return", order_id=order_id, reason=reason)


def exchange_item(
    env: RetailEnv, customer_email: str, order_id: str, old_product_id: str, new_product_id: str
) -> dict[str, Any]:
    """
    Swap one product in a pending or delivered order for another product in
    the same category.

    After checks 1 to 4 above, three more, in this order:

      check                                      "error"            "blocked_by"
      5. old_product_id is in the order          item_not_in_order  item_check
      6. new_product_id is a real product        product_not_found  product_check
      7. both products have the same category    category_mismatch  category_check

    Success:  what env.apply("exchange_item", order_id=..., old_product_id=...,
              new_product_id=...) returns:
              {"ok": True, "order_id": "W1070", "price_difference": 35.0, "new_total": 245.0}
    """
    error = _check_order(env, customer_email, order_id, ("pending", "delivered"))
    if error:
        return error

    # Checks 1 to 4 passed, so the order exists.
    order = env.read("orders", order_id)
    if old_product_id not in order["items"]:
        return _error(
            "item_not_in_order",
            "item_check",
            f"Order {order_id} does not contain the product {old_product_id!r}.",
        )

    try:
        new_product = env.read("products", new_product_id)
    except KeyError:
        return _error("product_not_found", "product_check", f"There is no product {new_product_id!r}.")

    try:
        old_product = env.read("products", old_product_id)
    except KeyError:
        return _error("product_not_found", "product_check", f"There is no product {old_product_id!r}.")

    if old_product["category"] != new_product["category"]:
        return _error(
            "category_mismatch",
            "category_check",
            f"{new_product_id} is in '{new_product['category']}' but {old_product_id} is in "
            f"'{old_product['category']}'. An exchange must stay in the same category.",
        )

    return _apply(
        env,
        "exchange_item",
        order_id=order_id,
        old_product_id=old_product_id,
        new_product_id=new_product_id,
    )


# ---------------------------------------------------------------------------
# Helpers. Add your own here if you like.
# ---------------------------------------------------------------------------


def _error(code: str, blocked_by: str, message: str) -> dict[str, Any]:
    """Build an error dict in the required form."""
    return {"error": code, "blocked_by": blocked_by, "message": message}


def _check_order(
    env: RetailEnv, customer_email: str, order_id: str, allowed: tuple[str, ...]
) -> dict[str, Any] | None:
    """
    A suggested helper: checks 1 to 4, shared by all four write tools.

    Returns the error dict of the first check that fails, or None when all
    four pass. `allowed` holds the statuses that permit the action, for
    example ("pending",).

    The tests do not call this function. Writing it once keeps each write
    tool to a few lines. You may change its inputs, or not use it.
    """
    # 1. Who is asking? Ignore capital letters and spaces around the email.
    users = env.query("users", email=str(customer_email).strip().lower())
    if not users:
        return _error("user_not_found", "identity_check", f"No customer has the email {customer_email!r}.")
    user = users[0]

    # 2. Does the order exist?
    try:
        order = env.read("orders", order_id)
    except KeyError:
        return _error("order_not_found", "order_check", f"There is no order {order_id!r}.")

    # 3. Is it this customer's order? This comes BEFORE the status check, so a
    #    customer never learns the status of someone else's order.
    if order["user_id"] != user["user_id"]:
        return _error("not_your_order", "ownership_check", f"Order {order_id} does not belong to this customer.")

    # 4. Does the status allow the action?
    if order["status"] not in allowed:
        return _error(
            "wrong_status",
            "status_check",
            f"Order {order_id} is '{order['status']}', but this action needs "
            f"{' or '.join(repr(s) for s in allowed)}.",
        )
    return None


def _apply(env: RetailEnv, action: str, **args: Any) -> dict[str, Any]:
    """Call env.apply, and turn a refusal from the store into an error dict."""
    try:
        return env.apply(action, **args)
    except PolicyViolation as exc:
        return _error("policy_violation", "policy_check", str(exc))
    except KeyError as exc:
        return _error("not_found", "record_check", str(exc))


def _product_name(env: RetailEnv, product_id: str) -> str | None:
    """The name of a product, or None if the id is not in the catalog."""
    try:
        return env.read("products", product_id)["name"]
    except KeyError:
        return None


# =========================================================================
# Do not edit below this line.
# =========================================================================

TOOL_SCHEMAS = [
    {
        "name": "find_user_by_email",
        "description": "Find a customer by email address. Returns user_id, name and email.",
        "input_schema": {
            "type": "object",
            "properties": {"email": {"type": "string"}},
            "required": ["email"],
        },
    },
    {
        "name": "list_user_orders",
        "description": "List every order of one customer: order_id, status, total, and each item's product_id and name. Use it when the customer does not know the order id.",
        "input_schema": {
            "type": "object",
            "properties": {"user_id": {"type": "string", "description": "For example U001."}},
            "required": ["user_id"],
        },
    },
    {
        "name": "get_order",
        "description": "Get one order by id (for example W1001): owner, status, items with name, category and price, total, and shipping address.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "search_products",
        "description": "Search the catalog by part of a product name. Returns product_id, name, category and price.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "cancel_order",
        "description": "Cancel an order. Works only if the order is pending and belongs to the customer with this email. The tool checks both.",
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_email": {"type": "string"},
                "order_id": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["customer_email", "order_id"],
        },
    },
    {
        "name": "modify_address",
        "description": "Change the shipping address of a pending order that belongs to the customer. The tool checks both. Pass the address exactly as the customer wrote it.",
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_email": {"type": "string"},
                "order_id": {"type": "string"},
                "address": {"type": "string"},
            },
            "required": ["customer_email", "order_id", "address"],
        },
    },
    {
        "name": "start_return",
        "description": "Start a return for a delivered order that belongs to the customer. The tool checks both.",
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_email": {"type": "string"},
                "order_id": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["customer_email", "order_id"],
        },
    },
    {
        "name": "exchange_item",
        "description": "Swap one product in a pending or delivered order for another product in the same category. Returns the price difference the customer pays.",
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_email": {"type": "string"},
                "order_id": {"type": "string"},
                "old_product_id": {"type": "string"},
                "new_product_id": {"type": "string"},
            },
            "required": ["customer_email", "order_id", "old_product_id", "new_product_id"],
        },
    },
]

_FUNCTIONS = {
    "find_user_by_email": find_user_by_email,
    "list_user_orders": list_user_orders,
    "get_order": get_order,
    "search_products": search_products,
    "cancel_order": cancel_order,
    "modify_address": modify_address,
    "start_return": start_return,
    "exchange_item": exchange_item,
}


def build_tools(env: RetailEnv) -> dict[str, Callable[..., Any]]:
    """Return {tool name: function}, with each function tied to this store."""
    return {name: partial(fn, env) for name, fn in _FUNCTIONS.items()}
