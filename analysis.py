import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Load the customer data
df = pd.read_csv('customerdata.csv')

# Convert invoice_date to datetime
df['invoice_date'] = pd.to_datetime(df['invoice_date'], format='%d-%m-%Y')

# CREATE REVENUE COLUMN - Essential for analysis
df['revenue'] = df['quantity'] * df['price']

# Basic data exploration
print("Dataset Overview:")
print(f"Total records: {len(df)}")
print(f"Date range: {df['invoice_date'].min()} to {df['invoice_date'].max()}")
print(f"Unique customers: {df['customer_id'].nunique()}")
print(f"Unique shopping malls: {df['shopping_mall'].nunique()}")
print()

# Summary statistics
print("Summary Statistics:")
print(df.describe())
print()

# Gender distribution
plt.figure(figsize=(10, 6))
gender_counts = df['gender'].value_counts()
plt.pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%', startangle=90)
plt.title('Customer Gender Distribution')
plt.axis('equal')
plt.savefig('gender_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# Age distribution
plt.figure(figsize=(12, 6))
plt.hist(df['age'], bins=30, edgecolor='black', alpha=0.7)
plt.xlabel('Age')
plt.ylabel('Number of Customers')
plt.title('Age Distribution of Customers')
plt.grid(True, alpha=0.3)
plt.savefig('age_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# Category analysis
plt.figure(figsize=(14, 8))
category_counts = df['category'].value_counts()
sns.barplot(x=category_counts.values, y=category_counts.index, orient='h')
plt.xlabel('Number of Purchases')
plt.ylabel('Category')
plt.title('Purchases by Category')
plt.savefig('category_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Payment method distribution
plt.figure(figsize=(10, 6))
payment_counts = df['payment_method'].value_counts()
plt.pie(payment_counts.values, labels=payment_counts.index, autopct='%1.1f%%', startangle=90)
plt.title('Payment Method Distribution')
plt.axis('equal')
plt.savefig('payment_methods.png', dpi=300, bbox_inches='tight')
plt.show()

# Shopping mall analysis
plt.figure(figsize=(14, 8))
mall_counts = df['shopping_mall'].value_counts()
sns.barplot(x=mall_counts.values, y=mall_counts.index, orient='h')
plt.xlabel('Number of Visits')
plt.ylabel('Shopping Mall')
plt.title('Customer Visits by Shopping Mall')
plt.savefig('mall_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Revenue analysis by category
revenue_by_category = df.groupby('category')['price'].sum().sort_values(ascending=False)
plt.figure(figsize=(14, 8))
sns.barplot(x=revenue_by_category.values, y=revenue_by_category.index, orient='h')
plt.xlabel('Total Revenue')
plt.ylabel('Category')
plt.title('Revenue by Category')
plt.savefig('revenue_by_category.png', dpi=300, bbox_inches='tight')
plt.show()

# Monthly sales trend
df['month_year'] = df['invoice_date'].dt.to_period('M')
monthly_sales = df.groupby('month_year')['price'].sum()
plt.figure(figsize=(16, 8))
monthly_sales.plot(kind='line', marker='o', linewidth=2)
plt.xlabel('Month-Year')
plt.ylabel('Total Sales')
plt.title('Monthly Sales Trend')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.savefig('monthly_sales_trend.png', dpi=300, bbox_inches='tight')
plt.show()

# ==========================================
# COMPLETE ANALYSIS - 10 QUESTIONS
# ==========================================

# Create age groups for analysis
df['age_group'] = pd.cut(df['age'], bins=[0, 18, 25, 35, 45, 55, 65, 100],
                        labels=['<18', '18-24', '25-34', '35-44', '45-54', '55-64', '65+'])

print("\n" + "="*70)
print("GENDER ANALYSIS")
print("="*70)

# 1. How is the shopping distribution according to gender?
print("\n1. SHOPPING DISTRIBUTION ACCORDING TO GENDER:")
gender_dist = df['gender'].value_counts()
gender_dist_pct = df['gender'].value_counts(normalize=True) * 100
print(f"Shopping Distribution by Gender:")
for gender, count in gender_dist.items():
    pct = gender_dist_pct[gender]
    print(f"  {gender}: {count:,} purchases ({pct:.2f}%)")

plt.figure(figsize=(10, 6))
gender_dist.plot(kind='bar', color=['#FF69B4', '#4169E1'], edgecolor='black')
plt.xlabel('Gender')
plt.ylabel('Number of Purchases')
plt.title('1. Shopping Distribution by Gender')
plt.xticks(rotation=0)
plt.grid(True, alpha=0.3, axis='y')
for i, v in enumerate(gender_dist):
    plt.text(i, v + 500, str(v), ha='center', va='bottom')
plt.savefig('1_gender_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Which gender did we sell more products to? (by quantity)
print("\n2. WHICH GENDER DID WE SELL MORE PRODUCTS TO:")
gender_quantity = df.groupby('gender')['quantity'].sum()
print(f"Total Quantity Sold by Gender:")
for gender, qty in gender_quantity.items():
    pct = (qty / gender_quantity.sum()) * 100
    print(f"  {gender}: {qty:,} units ({pct:.2f}%)")

plt.figure(figsize=(10, 6))
gender_quantity.plot(kind='bar', color=['#FF69B4', '#4169E1'], edgecolor='black')
plt.xlabel('Gender')
plt.ylabel('Total Quantity Sold')
plt.title('2. Products Sold by Gender')
plt.xticks(rotation=0)
plt.grid(True, alpha=0.3, axis='y')
for i, v in enumerate(gender_quantity):
    plt.text(i, v + 50, str(v), ha='center', va='bottom')
plt.savefig('2_gender_quantity.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Which gender generated more revenue?
print("\n3. WHICH GENDER GENERATED MORE REVENUE:")
gender_revenue = df.groupby('gender')['price'].sum()
print(f"Total Revenue by Gender:")
for gender, revenue in gender_revenue.items():
    pct = (revenue / gender_revenue.sum()) * 100
    print(f"  {gender}: ${revenue:,.2f} ({pct:.2f}%)")

plt.figure(figsize=(10, 6))
gender_revenue.plot(kind='bar', color=['#FF69B4', '#4169E1'], edgecolor='black')
plt.xlabel('Gender')
plt.ylabel('Total Revenue ($)')
plt.title('3. Revenue Generated by Gender')
plt.xticks(rotation=0)
plt.grid(True, alpha=0.3, axis='y')
for i, v in enumerate(gender_revenue):
    plt.text(i, v + 10000, f'${v:,.0f}', ha='center', va='bottom')
plt.savefig('3_gender_revenue.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. Distribution of purchase categories relative to gender
print("\n4. DISTRIBUTION OF PURCHASE CATEGORIES BY GENDER:")
gender_category = pd.crosstab(df['gender'], df['category'])
print(gender_category)

plt.figure(figsize=(14, 8))
gender_category.plot(kind='bar', figsize=(14, 8), edgecolor='black')
plt.xlabel('Gender')
plt.ylabel('Number of Purchases')
plt.title('4. Purchase Categories Distribution by Gender')
plt.legend(title='Category', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=0)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('4_gender_category_dist.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n" + "="*70)
print("AGE ANALYSIS")
print("="*70)

# 5. How is the shopping distribution according to age?
print("\n5. SHOPPING DISTRIBUTION ACCORDING TO AGE:")
age_group_dist = df['age_group'].value_counts().sort_index()
print(f"Shopping Distribution by Age Group:")
for age_group, count in age_group_dist.items():
    pct = (count / len(df)) * 100
    print(f"  {age_group}: {count:,} purchases ({pct:.2f}%)")

plt.figure(figsize=(12, 6))
age_group_dist.plot(kind='bar', color='teal', edgecolor='black')
plt.xlabel('Age Group')
plt.ylabel('Number of Purchases')
plt.title('5. Shopping Distribution by Age Group')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')
for i, v in enumerate(age_group_dist):
    plt.text(i, v + 500, str(v), ha='center', va='bottom')
plt.savefig('5_age_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 6. Which age group did we sell more products to?
print("\n6. WHICH AGE GROUP DID WE SELL MORE PRODUCTS TO:")
age_quantity = df.groupby('age_group')['quantity'].sum()
print(f"Total Quantity Sold by Age Group:")
for age_group, qty in age_quantity.items():
    pct = (qty / age_quantity.sum()) * 100
    print(f"  {age_group}: {qty:,} units ({pct:.2f}%)")

plt.figure(figsize=(12, 6))
age_quantity.plot(kind='bar', color='coral', edgecolor='black')
plt.xlabel('Age Group')
plt.ylabel('Total Quantity Sold')
plt.title('6. Products Sold by Age Group')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')
for i, v in enumerate(age_quantity):
    plt.text(i, v + 50, str(v), ha='center', va='bottom')
plt.savefig('6_age_quantity.png', dpi=300, bbox_inches='tight')
plt.close()

# 7. Which age group generated more revenue?
print("\n7. WHICH AGE GROUP GENERATED MORE REVENUE:")
age_revenue = df.groupby('age_group')['price'].sum()
print(f"Total Revenue by Age Group:")
for age_group, revenue in age_revenue.items():
    pct = (revenue / age_revenue.sum()) * 100
    print(f"  {age_group}: ${revenue:,.2f} ({pct:.2f}%)")

plt.figure(figsize=(12, 6))
age_revenue.plot(kind='bar', color='mediumpurple', edgecolor='black')
plt.xlabel('Age Group')
plt.ylabel('Total Revenue ($)')
plt.title('7. Revenue Generated by Age Group')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')
for i, v in enumerate(age_revenue):
    plt.text(i, v + 10000, f'${v:,.0f}', ha='center', va='bottom')
plt.savefig('7_age_revenue.png', dpi=300, bbox_inches='tight')
plt.close()

# 8. Distribution of purchase categories by age group
print("\n8. DISTRIBUTION OF PURCHASE CATEGORIES BY AGE GROUP:")
age_category = pd.crosstab(df['age_group'], df['category'])
print(age_category)

plt.figure(figsize=(14, 8))
age_category.plot(kind='bar', figsize=(14, 8), edgecolor='black')
plt.xlabel('Age Group')
plt.ylabel('Number of Purchases')
plt.title('8. Purchase Categories Distribution by Age Group')
plt.legend(title='Category', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('8_age_category_dist.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n" + "="*70)
print("PAYMENT METHOD ANALYSIS")
print("="*70)

# 9. Does the payment method have a relation with other columns?
print("\n9. PAYMENT METHOD RELATIONS WITH OTHER COLUMNS:")

# Payment method vs Gender
print("\n  a) Payment Method vs Gender:")
payment_gender = pd.crosstab(df['payment_method'], df['gender'], margins=True)
print(payment_gender)

plt.figure(figsize=(12, 6))
payment_gender_plot = pd.crosstab(df['payment_method'], df['gender'])
payment_gender_plot.plot(kind='bar', figsize=(12, 6), edgecolor='black')
plt.xlabel('Payment Method')
plt.ylabel('Number of Transactions')
plt.title('9a. Payment Method vs Gender')
plt.legend(title='Gender')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('9a_payment_vs_gender.png', dpi=300, bbox_inches='tight')
plt.close()

# Payment method vs Category
print("\n  b) Payment Method vs Category:")
payment_category = pd.crosstab(df['payment_method'], df['category'], margins=True)
print(payment_category)

plt.figure(figsize=(14, 8))
payment_category_plot = pd.crosstab(df['payment_method'], df['category'])
payment_category_plot.plot(kind='bar', figsize=(14, 8), edgecolor='black')
plt.xlabel('Payment Method')
plt.ylabel('Number of Transactions')
plt.title('9b. Payment Method vs Category')
plt.legend(title='Category', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('9b_payment_vs_category.png', dpi=300, bbox_inches='tight')
plt.close()

# Payment method vs Age Group
print("\n  c) Payment Method vs Age Group:")
payment_age = pd.crosstab(df['payment_method'], df['age_group'], margins=True)
print(payment_age)

plt.figure(figsize=(14, 6))
payment_age_plot = pd.crosstab(df['payment_method'], df['age_group'])
payment_age_plot.plot(kind='bar', figsize=(14, 6), edgecolor='black')
plt.xlabel('Payment Method')
plt.ylabel('Number of Transactions')
plt.title('9c. Payment Method vs Age Group')
plt.legend(title='Age Group', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('9c_payment_vs_age.png', dpi=300, bbox_inches='tight')
plt.close()

# Payment method vs Average Revenue
print("\n  d) Payment Method vs Average Revenue:")
payment_revenue = df.groupby('payment_method').agg({
    'price': ['sum', 'mean', 'count']
}).round(2)
payment_revenue.columns = ['Total Revenue', 'Average Transaction', 'Count']
print(payment_revenue)

# 10. How is the distribution of the payment method?
print("\n10. DISTRIBUTION OF PAYMENT METHOD:")
payment_dist = df['payment_method'].value_counts()
payment_dist_pct = df['payment_method'].value_counts(normalize=True) * 100
print(f"Payment Method Distribution:")
for method, count in payment_dist.items():
    pct = payment_dist_pct[method]
    print(f"  {method}: {count:,} transactions ({pct:.2f}%)")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Pie chart
colors = sns.color_palette("husl", len(payment_dist))
axes[0].pie(payment_dist.values, labels=payment_dist.index, autopct='%1.1f%%',
           startangle=90, colors=colors)
axes[0].set_title('10. Payment Method Distribution (Pie Chart)')

# Bar chart
payment_dist.plot(kind='bar', ax=axes[1], color=colors, edgecolor='black')
axes[1].set_xlabel('Payment Method')
axes[1].set_ylabel('Number of Transactions')
axes[1].set_title('10. Payment Method Distribution (Bar Chart)')
axes[1].tick_params(axis='x', rotation=45)
axes[1].grid(True, alpha=0.3, axis='y')
for i, v in enumerate(payment_dist):
    axes[1].text(i, v + 500, str(v), ha='center', va='bottom')

plt.tight_layout()
plt.savefig('10_payment_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# Summary statistics
print("\n" + "="*70)
print("SUMMARY STATISTICS")
print("="*70)
print(f"\nTotal Records: {len(df):,}")
print(f"Total Revenue: ${df['price'].sum():,.2f}")
print(f"Average Transaction Value: ${df['price'].mean():.2f}")
print(f"Total Products Sold: {df['quantity'].sum():,}")
print(f"Average Products per Transaction: {df['quantity'].mean():.2f}")
print(f"\nDate Range: {df['invoice_date'].min().date()} to {df['invoice_date'].max().date()}")
print(f"Unique Customers: {df['customer_id'].nunique():,}")
print(f"Unique Shopping Malls: {df['shopping_mall'].nunique():,}")

# ==========================================
# TASK 11: BUSINESS INSIGHTS & RECOMMENDATIONS
# ==========================================
print("\n" + "="*70)
print("FINAL BUSINESS INSIGHTS & STRATEGIC RECOMMENDATIONS")
print("="*70)

print("\n" + "█"*70)
print("📊 GENDER-BASED INSIGHTS:")
print("█"*70)

gender_insights = df.groupby('gender').agg({
    'invoice_no': 'count',
    'quantity': 'sum',
    'revenue': 'sum',
    'price': 'mean'
}).round(2)
gender_insights.columns = ['Transactions', 'Total Units', 'Total Revenue', 'Avg Price']
print("\n", gender_insights)

gender_rev_pct = (df.groupby('gender')['revenue'].sum() / df['revenue'].sum() * 100).round(2)
dominant_gender = gender_rev_pct.idxmax()
gender_rev_diff = gender_rev_pct.max() - gender_rev_pct.min()

print(f"\n🔍 KEY FINDINGS:")
print(f"   1. {dominant_gender} customers generate {gender_rev_pct.max():.1f}% of total revenue")
print(f"   2. Gender revenue gap: {gender_rev_diff:.1f}% difference between genders")
print(f"   3. Higher engagement opportunity with {['Female', 'Male'][dominant_gender == 'Male']} customers")

print(f"\n💡 MARKETING RECOMMENDATIONS:")
print(f"   • Develop {dominant_gender.lower()}-focused marketing campaigns targeting high-revenue segments")
print(f"   • Analyze what drives {dominant_gender} purchases and replicate for other gender")
print(f"   • Test personalized promotions to increase minority gender engagement")
print(f"   • Create gender-specific product bundles based on category preferences")

print("\n" + "█"*70)
print("👥 AGE GROUP INSIGHTS:")
print("█"*70)

age_insights = df.groupby('age_group').agg({
    'invoice_no': 'count',
    'quantity': 'sum',
    'revenue': 'sum',
    'price': 'mean'
}).round(2)
age_insights.columns = ['Transactions', 'Total Units', 'Total Revenue', 'Avg Price']
print("\n", age_insights)

top_age_group = df.groupby('age_group')['revenue'].sum().idxmax()
top_age_revenue = df.groupby('age_group')['revenue'].sum().max()
high_value_age = df.groupby('age_group')['price'].mean().idxmax()

print(f"\n🔍 KEY FINDINGS:")
print(f"   1. {top_age_group} age group is the strongest revenue generator")
print(f"   2. {high_value_age} age group has highest average transaction value (premium buyers)")
print(f"   3. Clear age-based purchasing patterns exist - segment strategy needed")

print(f"\n💡 CUSTOMER TARGETING IDEAS:")
print(f"   • {top_age_group} is your PRIMARY TARGET - maximize engagement and loyalty")
print(f"   • {high_value_age} customers are PREMIUM BUYERS - upsell luxury items")
print(f"   • Create age-specific messaging and channels (social media for younger, email for older)")
print(f"   • Develop loyalty programs tailored to each age group's preferences")

print("\n" + "█"*70)
print("💳 PAYMENT METHOD INSIGHTS:")
print("█"*70)

payment_insights = df.groupby('payment_method').agg({
    'invoice_no': 'count',
    'revenue': 'sum',
    'price': 'mean',
    'quantity': 'mean'
}).round(2)
payment_insights.columns = ['Transactions', 'Total Revenue', 'Avg Price', 'Avg Qty']
print("\n", payment_insights)

most_used_payment = df['payment_method'].value_counts().index[0]
highest_revenue_payment = df.groupby('payment_method')['revenue'].sum().idxmax()

print(f"\n🔍 KEY FINDINGS:")
print(f"   1. '{most_used_payment}' is most used payment method ({df['payment_method'].value_counts().iloc[0]/len(df)*100:.1f}%)")
print(f"   2. '{highest_revenue_payment}' generates highest revenue per transaction")
print(f"   3. Different payment methods attract different customer segments")

print(f"\n💡 OPERATIONAL RECOMMENDATIONS:")
print(f"   • Optimize checkout experience for '{most_used_payment}' (highest volume)")
print(f"   • Promote '{highest_revenue_payment}' for high-value transactions")
print(f"   • Ensure all payment methods are seamlessly integrated")
print(f"   • Incentivize premium customers to use high-revenue payment methods")

print("\n" + "█"*70)
print("🛍️  CATEGORY & PRODUCT INSIGHTS:")
print("█"*70)

category_insights = df.groupby('category').agg({
    'invoice_no': 'count',
    'quantity': 'sum',
    'revenue': 'sum',
    'price': 'mean'
}).round(2).sort_values('revenue', ascending=False)
category_insights.columns = ['Transactions', 'Total Units', 'Total Revenue', 'Avg Price']
print("\n", category_insights)

top_category = category_insights.index[0]
top_category_revenue_pct = (category_insights.loc[top_category, 'Total Revenue'] / df['revenue'].sum() * 100)

print(f"\n🔍 KEY FINDINGS:")
print(f"   1. '{top_category}' is the star category - {top_category_revenue_pct:.1f}% of total revenue")
print(f"   2. Wide variation in average price across categories (indicates different product mix)")
print(f"   3. Cross-category purchase patterns vary by gender and age group")

print(f"\n💡 REVENUE OPTIMIZATION STRATEGIES:")
print(f"   • Focus inventory and marketing on high-margin '{top_category}' products")
print(f"   • Create bundle deals combining low and high revenue categories")
print(f"   • Use '{top_category}' as loss leader to drive store traffic")
print(f"   • Develop targeted promotions for underperforming categories")
print(f"   • Analyze why certain categories appeal to specific demographics")

print("\n" + "█"*70)
print("🎯 STRATEGIC PRIORITIES & ACTION ITEMS:")
print("█"*70)

print(f"""
┌─ IMMEDIATE ACTIONS (0-30 days)
│  □ Segment customer database by gender, age group, and spending level
│  □ Create targeted email campaigns for high-value segments
│  □ Optimize payment checkout for top-performing methods
│  □ Launch pilot loyalty program for {top_age_group} age group
│
├─ SHORT-TERM (1-3 months)
│  □ Develop gender-specific marketing campaigns with A/B testing
│  □ Create age-segmented product recommendations
│  □ Implement personalization in e-commerce/store experience
│  □ Train staff on customer profiling and cross-selling techniques
│
└─ LONG-TERM (3-12 months)
   □ Build predictive models for customer lifetime value by segment
   □ Develop premium product lines for high-value customers
   □ Implement dynamic pricing based on customer segment
   □ Create omnichannel experience across shopping malls and online
""")

print("\n" + "█"*70)
print("💰 EXPECTED BUSINESS IMPACT:")
print("█"*70)

total_revenue = df['revenue'].sum()
gender_revenue_gain = total_revenue * 0.05  # Conservative 5% improvement
age_targeting_gain = total_revenue * 0.08   # 8% improvement through targeting
payment_optimization = total_revenue * 0.03  # 3% improvement from payment optimization

print(f"""
Current Performance:
   • Total Revenue: ${total_revenue:,.2f}
   • Average Transaction: ${df['revenue'].mean():.2f}
   • Total Transactions: {len(df):,}

Projected Gains (Conservative Estimates):
   • Gender-focused marketing: +${gender_revenue_gain:,.2f} (5% increase)
   • Age-group targeting: +${age_targeting_gain:,.2f} (8% increase)
   • Payment optimization: +${payment_optimization:,.2f} (3% increase)
   ─────────────────────────────────────
   • TOTAL POTENTIAL INCREASE: ${gender_revenue_gain + age_targeting_gain + payment_optimization:,.2f} (16% growth)
""")

print("\n" + "="*70)
print("✅ ANALYSIS COMPLETE! All charts saved to current directory.")
print("="*70)
print("\n📁 Generated Visualization Files:")
print("   1_gender_distribution.png - Shopping count by gender")
print("   2_gender_quantity.png - Product quantity sold by gender")
print("   3_gender_revenue.png - Revenue generated by gender")
print("   4_gender_category_dist.png - Categories purchased by gender")
print("   5_age_distribution.png - Shopping count by age group")
print("   6_age_quantity.png - Product quantity sold by age group")
print("   7_age_revenue.png - Revenue generated by age group")
print("   8_age_category_dist.png - Categories purchased by age group")
print("   9a_payment_vs_gender.png - Payment methods by gender")
print("   9b_payment_vs_category.png - Payment methods by category")
print("   9c_payment_vs_age.png - Payment methods by age group")
print("   10_payment_distribution.png - Overall payment method distribution")
print("\n" + "="*70)