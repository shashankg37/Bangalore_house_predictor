# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Undecided / Inferred:** Prospective Bengaluru homebuyers or renters checking property price estimates, as well as recruiters or peers reviewing the app as an ML portfolio piece. (Primary audience question was skipped during init.)

## Product Purpose

Deliver a clean, credible Bengaluru residential property price estimator that gives instant estimates in ₹ Lakhs and price per sqft while also serving as a polished ML portfolio showcase.

## Positioning

Location-aware Bengaluru house price estimation across 254 localities powered by a trained Linear Regression model on 5,600+ listings (R² = 0.87), packaged as an interactive web tool.

## Operating Context

A Streamlit web application (`app.py`) backed by a pre-trained scikit-learn model (`banglore_home_prices_model.pickle`) and column schema (`columns.json`). Visitors select property parameters and trigger a price prediction on demand.

## Capabilities and Constraints

- **Inputs:** Location (254 Bengaluru localities), Total Sqft (300–10,000), BHK (1–6), Bathrooms (1–6), and Balconies (0–3).
- **Outputs:** Estimated price in ₹ Lakhs (`₹{price} L`) and calculated rate per sqft (`₹{ppsf:,}`).
- **Evolution:** Open to larger product and UX enhancements, including charts, multi-page views, or additional inputs.

## Brand Commitments

- **Product Name:** Bengaluru House Price Predictor
- **Attribution:** Built by Shashank · Bengaluru Housing Dataset · ML Beginner Project

## Evidence on Hand

- `app.py` — Streamlit application and prediction logic
- `banglore_home_prices_model.pickle` — Trained Linear Regression model
- `columns.json` — Feature columns including 254 `location_*` entries
- **Model/Dataset facts in app:** 5,600+ listings, 254 locations, R² = 0.87 (no external testimonials, live market feeds, or user reviews exist; do not fabricate).

## Product Principles

1. Keep property estimation fast, clear, and easy to scan on desktop and mobile.
2. Communicate model estimates transparently without overclaiming real-time market precision.
3. Combine everyday tool usability with portfolio-worthy visual and technical craft.
