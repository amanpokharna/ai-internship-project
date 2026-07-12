"""
Customer Service Chatbot (Rule-based + Simple NLP)
Run as: python customer_service_chatbot.py
"""

import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Ensure required NLTK data is available (run once if missing):
# nltk.download('wordnet')
# nltk.download('punkt')
# nltk.download('omw-1.4')

lemmatizer = WordNetLemmatizer()

# -------------------------
# Helper: simple NLP utils
# -------------------------

def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def get_lemmas(sentence: str) -> list[str]:
    tokens = word_tokenize(sentence.lower())
    return [lemmatizer.lemmatize(tok) for tok in tokens]

def contains_any(words: list[str], targets: list[str]) -> bool:
    return any(t in words for t in targets)

# -------------------------
# Knowledge / Rules
# -------------------------

# Basic greetings
GREETINGS = ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"]
GREETING_RESPONSES = [
    "Hello! How can I help you today?",
    "Hi there! Welcome to our customer support.",
    "Hey! What can I do for you?",
]

# Farewells
FAREWELL = ["bye", "goodbye", "see you", "exit", "quit"]
FAREWELL_RESPONSE = "Thank you for reaching us. Goodbye!"

# Order-related queries
ORDER_KEYWORDS = ["order", "purchase", "buy", "placed", "booked"]
ORDER_STATUS_KEYWORDS = ["status", "where", "is my", "my order", "track"]
ORDER_STATUS_RESPONSES = [
    "You can track your order using the order ID on our website under 'Track Order'.",
    "To check your order status, please log in and go to 'My Orders' section.",
    "If you have your order ID, you can track it on our tracking page.",
]

# Shipping / Delivery
SHIPPING_KEYWORDS = ["shipping", "delivery", "dispatch", "send", "arrive"]
SHIPPING_TIME_KEYWORDS = ["time", "how long", "when", "days", "soon"]
SHIPPING_TIME_RESPONSES = [
    "Standard delivery usually takes 3–5 business days.",
    "Express shipping takes 1–2 business days.",
    "Delivery time depends on your location and the shipping method you chose.",
]

# Returns / Refunds
RETURN_KEYWORDS = ["return", "refund", "exchange", "back", "change"]
RETURN_POLICY_RESPONSES = [
    "You can return items within 7 days of delivery if they are in original condition.",
    "For refunds, please initiate a return request on our website. Once approved, refunds are processed within 5–7 days.",
    "Exchanges can be done for the same product in a different size/color, subject to availability.",
]

# Contact / Support
CONTACT_KEYWORDS = ["contact", "support", "help", "call", "email", "phone", "reach"]
CONTACT_RESPONSES = [
    "You can contact our support team at support@example.com or call +91-XX-XXXX-XXXX.",
    "Our customer support is available from 9 AM to 6 PM, Monday to Saturday.",
    "For faster assistance, please use the 'Contact Us' form on our website.",
]

# Pricing / Discount
PRICE_KEYWORDS = ["price", "cost", "how much", "discount", "coupon", "offer"]
PRICE_RESPONSES = [
    "Prices are listed on each product page. Discounts and offers are shown there as well.",
    "You can apply coupon codes during checkout under 'Apply Coupon'.",
    "For current offers, check the 'Offers' section on our website.",
]

# Product info
PRODUCT_KEYWORDS = ["product", "item", "details", "specification", "feature"]
PRODUCT_RESPONSES = [
    "Product details and specifications are available on each product page.",
    "You can see images, features, and size options on the product page.",
]

# Default responses
DEFAULT_RESPONSES = [
    "I'm not sure I understand. Could you please rephrase your question?",
    "I can help with order status, shipping, returns, contact info, and product details. What would you like to know?",
]

# -------------------------
# Chatbot logic
# -------------------------

def get_response(user_input: str) -> str:
    text = normalize_text(user_input)
    words = get_lemmas(text)

    # Farewell
    if contains_any(words, [w for w in FAREWELL]) or text in FAREWELL:
        return FAREWELL_RESPONSE

    # Greetings
    if contains_any(words, [w for w in GREETINGS]) or text in GREETINGS:
        return GREETING_RESPONSES[len(words) % len(GREETING_RESPONSES)]

    # Order status
    if contains_any(words, ORDER_KEYWORDS) and contains_any(words, ORDER_STATUS_KEYWORDS):
        return ORDER_STATUS_RESPONSES[len(words) % len(ORDER_STATUS_RESPONSES)]

    # Shipping / delivery time
    if contains_any(words, SHIPPING_KEYWORDS) and contains_any(words, SHIPPING_TIME_KEYWORDS):
        return SHIPPING_TIME_RESPONSES[len(words) % len(SHIPPING_TIME_RESPONSES)]

    # Returns / refunds
    if contains_any(words, RETURN_KEYWORDS):
        return RETURN_POLICY_RESPONSES[len(words) % len(RETURN_POLICY_RESPONSES)]

    # Contact / support
    if contains_any(words, CONTACT_KEYWORDS):
        return CONTACT_RESPONSES[len(words) % len(CONTACT_RESPONSES)]

    # Price / discount
    if contains_any(words, PRICE_KEYWORDS):
        return PRICE_RESPONSES[len(words) % len(PRICE_RESPONSES)]

    # Product info
    if contains_any(words, PRODUCT_KEYWORDS):
        return PRODUCT_RESPONSES[len(words) % len(PRODUCT_RESPONSES)]

    # Default
    return DEFAULT_RESPONSES[len(words) % len(DEFAULT_RESPONSES)]

def chat_loop():
    print("Customer Service Chatbot")
    print("Type 'bye' to exit.")
    print("-" * 40)

    while True:
        try:
            user_input = input("You: ").strip()
        except EOFError:
            print("\nBot: Goodbye!")
            break

        if not user_input:
            continue

        response = get_response(user_input)
        print(f"Bot: {response}\n")

        # Explicit exit
        text = normalize_text(user_input)
        words = get_lemmas(text)
        if contains_any(words, [w for w in FAREWELL]) or text in FAREWELL:
            break

# -------------------------
# Entry point
# -------------------------

if __name__ == "__main__":
    chat_loop()