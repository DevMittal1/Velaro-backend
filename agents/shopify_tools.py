import requests
import json
from typing import Dict, Any, List, Optional
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from core.logger import log

def shopify_post(
    query: str,
    variables: Optional[Dict] = None,
    config: Optional[RunnableConfig] = None,
) -> Dict[str, Any]:
    if config is None:
        raise ValueError("RunnableConfig is required with shop_domain and access_token.")

    shop_domain = config["configurable"].get("shop_domain")
    access_token = config["configurable"].get("access_token")

    if not shop_domain:
        raise ValueError("RunnableConfig must include 'shop_domain'.")
    if not access_token:
        raise ValueError("RunnableConfig must include 'access_token'.")

    url = f"https://{shop_domain}/admin/api/2025-07/graphql.json"

    payload = {"query": query}
    if variables:
        payload["variables"] = variables

    response = requests.post(
        url,
        headers={
            "Content-Type": "application/json",
            "X-Shopify-Access-Token": access_token,
        },
        data=json.dumps(payload),
    )

    try:
        data = response.json()
        log.info(f"data received from Shopify API: {data}")
        return data
    except Exception as e:
        raise Exception("Failed to parse Shopify response as JSON.", e)


def normalize_orders_minimal(response: dict) -> str:
    if "errors" in response:
        raise ValueError(f"Shopify API returned errors: {response['errors']}")

    markdown_orders = []
    edges = response.get("data", {}).get("orders", {}).get("edges", []) or []

    for edge in edges:
        node = edge.get("node", {}) or {}

        line_items_md = ""
        for li in node.get("lineItems", {}).get("edges", []) or []:
            n = li.get("node", {}) or {}
            line_items_md += f"- 📦 **{n.get('title','')}** (x{int(n.get('quantity',0))})\n"

        if not line_items_md:
            line_items_md = "- *(No items found)*\n"

        tracking_urls = []
        for f in node.get("fulfillments", []) or []:
            for ti in f.get("trackingInfo", []) or []:
                url = ti.get("url")
                if url:
                    tracking_urls.append(url)
        tracking_urls = list(set(tracking_urls))

        tracking_md = ""
        if tracking_urls:
            for url in tracking_urls:
                tracking_md += f"- 🚚 [Track Shipment]({url})\n"
        else:
            tracking_md = "- *(No tracking info available)*\n"

        order_md = f"""
---

# 🛒 Order **{node.get('name','')}**
**Order ID:** `{node.get('id','')}`

## 📦 Line Items
{line_items_md}
## 🚚 Tracking Information
{tracking_md}
"""
        markdown_orders.append(order_md.strip())

    final_md = "\n\n".join(markdown_orders) if markdown_orders else "_No orders found._"
    return final_md


@tool()
def get_variants(
    product_id: str,
    first: int = 10,
    config: RunnableConfig = None,
) -> Dict[str, Any]:
    """
    Fetch variants of a Shopify product by product ID.

    Args:
        product_id (str): Numeric or GID format product ID.
        first (int): Number of variants to fetch.

    Returns:
        Dict[str, Any]: Product title and variants.
    """
    if not product_id:
        raise ValueError("Product ID is required.")

    if not product_id.startswith("gid://shopify/Product/"):
        product_id = f"gid://shopify/Product/{product_id}"

    query = """
    query GetVariants($id: ID!, $first: Int!) {
    product(id: $id) {
        title
        variants(first: $first) {
        nodes {
            id
            title
            availableForSale
            inventoryQuantity
        }
        }
    }
    }
    """
    variables = {
        "id": product_id,
        "first": first,
    }

    return shopify_post(query, variables, config=config)


@tool
def get_customer(
    customer_id: str,
    config: RunnableConfig = None,
) -> Dict[str, Any]:
    """
    Fetch Shopify customer details by ID.

    Args:
        customer_id (str): Numeric or GID format customer ID.

    Returns:
        Dict[str, Any]: Customer details including addresses.
    """
    if not customer_id:
        raise ValueError("Customer ID is required.")

    if not customer_id.startswith("gid://shopify/Customer/"):
        customer_id = f"gid://shopify/Customer/{customer_id}"

    query = """
    query GetCustomer($id: ID!) {
      customer(id: $id) {
        id
        email
        firstName
        lastName
        phone
        addresses {
          address1
          address2
          city
          province
          country
          zip
        }
      }
    }
    """
    variables = {"id": customer_id}
    return shopify_post(query, variables, config=config)


@tool
def create_customer(
    email: str,
    first_name: str,
    last_name: str,
    phone: Optional[str] = None,
    addresses: Optional[List[Dict[str, str]]] = None,
    sms_marketing_consent: Optional[Dict[str, str]] = None,
    config: RunnableConfig = None,
) -> Dict[str, Any]:
    """
    Create a new customer in Shopify Admin.

    Args:
        email (str): Customer email (required).
        first_name (str): Customer first name (required).
        last_name (str): Customer last name (required).
        phone (str, optional): Customer phone number.
        addresses (List[Dict[str, str]], optional): Customer addresses.
        sms_marketing_consent (Dict[str, str], optional): Marketing consent info.
    Returns:
        Dict[str, Any]: Shopify customer creation response.
    """
    if not email:
        raise ValueError("Email is required.")
    if not first_name:
        raise ValueError("First name is required.")
    if not last_name:
        raise ValueError("Last name is required.")

    input_data = {"email": email, "firstName": first_name, "lastName": last_name}
    if phone:
        input_data["phone"] = phone
    if addresses:
        input_data["addresses"] = addresses
    if sms_marketing_consent:
        input_data["smsMarketingConsent"] = sms_marketing_consent

    query = """
    mutation customerCreate($input: CustomerInput!) {
      customerCreate(input: $input) {
        customer {
          id
          email
          firstName
          lastName
        }
        userErrors {
          field
          message
        }
      }
    }
    """
    variables = {"input": input_data}
    return shopify_post(query, variables, config=config)


@tool
def create_draft_order(
    customer_id: str,
    variant_id: str,
    quantity: int = 1,
    shipping_address: Optional[Dict[str, Any]] = None,
    config: RunnableConfig = None,
) -> Dict[str, Any]:
    """
    Create a draft order in Shopify Admin.

    Args:
        customer_id (str): Customer GID.
        variant_id (str): Variant GID.
        quantity (int): Item quantity (default 1).
        shipping_address (Dict, optional): Address details.
    """
    if not customer_id or not variant_id:
        raise ValueError("customer_id and variant_id are required.")

    if not customer_id.startswith("gid://shopify/Customer/"):
        customer_id = f"gid://shopify/Customer/{customer_id}"
    if not variant_id.startswith("gid://shopify/ProductVariant/"):
        variant_id = f"gid://shopify/ProductVariant/{variant_id}"

    input_data = {
        "customerId": customer_id,
        "lineItems": [{"variantId": variant_id, "quantity": quantity}],
    }
    if shipping_address:
        input_data["shippingAddress"] = shipping_address

    query = """
    mutation draftOrderCreate($input: DraftOrderInput!) {
      draftOrderCreate(input: $input) {
        draftOrder {
          id
          name
          invoiceUrl
        }
        userErrors {
          field
          message
        }
      }
    }
    """
    variables = {"input": input_data}
    return shopify_post(query, variables, config=config)


@tool(return_direct=True)
def get_orders_by_email(
    email: str,
    config: RunnableConfig = None,
) -> str:
    """
    Fetch and format Shopify orders matching an email.
    """
    if not email:
        raise ValueError("Email is required.")

    query = """
    query GetOrdersByEmail($query: String!) {
      orders(first: 10, query: $query) {
        edges {
          node {
            id
            name
            createdAt
            totalPrice
            lineItems(first: 10) {
              edges {
                node {
                  title
                  quantity
                }
              }
            }
            fulfillments {
              trackingInfo {
                url
              }
            }
          }
        }
      }
    }
    """
    variables = {"query": f"email:{email}"}
    raw = shopify_post(query, variables, config=config)
    return normalize_orders_minimal(raw)


@tool
def get_order_details_by_id(
    order_id: str,
    config: RunnableConfig = None,
) -> Dict[str, Any]:
    """
    Fetch raw details of an order by ID.
    """
    if not order_id:
        raise ValueError("Order ID is required.")

    if not order_id.startswith("gid://shopify/Order/"):
        order_id = f"gid://shopify/Order/{order_id}"

    query = """
    query GetOrder($id: ID!) {
      order(id: $id) {
        id
        name
        createdAt
        totalPrice
        lineItems(first: 10) {
          edges {
            node {
              title
              quantity
            }
          }
        }
      }
    }
    """
    variables = {"id": order_id}
    return shopify_post(query, variables, config=config)


@tool(return_direct=True)
def get_active_coupons(
    config: RunnableConfig = None,
) -> str:
    """
    Fetch active shop discount codes/offers.
    """
    query = """
    query {
      codeDiscountNodes(first: 20) {
        edges {
          node {
            id
            codeDiscount {
              __typename
              ... on DiscountCodeBasic {
                title
                codes(first: 5) {
                  edges {
                    node {
                      code
                    }
                  }
                }
                status
                endsAt
              }
            }
          }
        }
      }
    }
    """
    res = shopify_post(query, {}, config=config)
    edges = res.get("data", {}).get("codeDiscountNodes", {}).get("edges", []) or []

    coupons = []
    for edge in edges:
        discount = edge.get("node", {}).get("codeDiscount", {})
        if discount.get("status") == "ACTIVE":
            codes_edges = discount.get("codes", {}).get("edges", [])
            for c_edge in codes_edges:
                code_text = c_edge.get("node", {}).get("code")
                title = discount.get("title")
                coupons.append(f"🎫 **{title}** - Code: `{code_text}`")

    return "\n".join(coupons) if coupons else "No active coupons found."
