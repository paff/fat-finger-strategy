#!/usr/bin/env python3
"""
FUTU Historical Deals Skill

A Claude Code skill for retrieving historical delivery orders (filled orders) 
from FUTU trading accounts.

Usage:
    python skills/futu-deals.py [OPTIONS]

Options:
    --days <int>            Number of days to look back (default: 30, max: 90)
    --start <YYYY-MM-DD>    Start date for query
    --end <YYYY-MM-DD>      End date for query
    --code <str>            Filter by stock code (e.g., HK.00700, US.AAPL)
    --market <str>          Filter by market (HK, US, CN)
    --account <str>         Account ID (uses first account if not specified)
    --env <str>             Trading environment: REAL or SIMULATE (default: from config)
    --format <str>          Output format: json, csv, table (default: table)
    --export <path>         Export results to file
    --summary               Show summary statistics only

Examples:
    # Get last 7 days of deals
    python skills/futu-deals.py --days 7

    # Get deals for specific stock
    python skills/futu-deals.py --code HK.00700 --start 2025-12-01

    # Export to CSV
    python skills/futu-deals.py --days 30 --format csv --export deals.csv

    # Show summary only
    python skills/futu-deals.py --days 30 --summary

API Documentation:
https://openapi.futunn.com/futu-api-doc/en/trade/get-history-order-fill-list.html

Requirements:
- FUTU OpenD running on 127.0.0.1:11111
- Live trading account (paper trading not supported)
"""

import sys
import os
import json
import csv
import argparse
import asyncio
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.connectors.futu_connector import FUTUConnector


class FUTUDealsSkill:
    """FUTU Historical Deals Skill Implementation"""
    
    def __init__(self):
        self.connector = FUTUConnector()
    
    async def get_deals(
        self,
        days: Optional[int] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        code: Optional[str] = None,
        market: Optional[str] = None,
        account: Optional[str] = None,
        trd_env: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve historical deals with specified filters
        
        Args:
            days: Number of days to look back
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            code: Stock code filter
            market: Market filter (HK, US, CN)
            account: Account ID
            trd_env: Trading environment (REAL or SIMULATE)
            
        Returns:
            List of deal records
        """
        try:
            await self.connector.connect()
            
            # Use the comprehensive method with all parameters
            deals = await self.connector.get_historical_deals(
                account_id=account or "",
                code=code or "",
                deal_market=market,
                start=start,
                end=end,
                trd_env=trd_env
            )
            
            return deals
            
        finally:
            await self.connector.disconnect()
    
    def format_table(self, deals: List[Dict[str, Any]]) -> str:
        """Format deals as a text table"""
        if not deals:
            return "No deals found."
        
        # Table header
        output = "\n"
        output += "="*120 + "\n"
        output += f"{'Time':<20} {'Code':<12} {'Name':<15} {'Side':<5} {'Qty':<10} {'Price':<10} {'Market':<6}\n"
        output += "="*120 + "\n"
        
        # Table rows
        for deal in deals:
            # Use trd_market as fallback for deal_market
            market = deal.get('deal_market') or deal.get('trd_market') or ''
            price = deal.get('dealt_avg_price') or deal.get('price') or 0
            
            output += (
                f"{deal.get('create_time', ''):<20} "
                f"{deal.get('code', ''):<12} "
                f"{deal.get('stock_name', '')[:15]:<15} "
                f"{deal.get('trd_side', ''):<5} "
                f"{deal.get('qty', 0):<10.2f} "
                f"{price:<10.3f} "
                f"{str(market):<6}\n"
            )
        
        output += "="*120 + "\n"
        output += f"Total: {len(deals)} deals\n"
        
        return output
    
    def format_json(self, deals: List[Dict[str, Any]]) -> str:
        """Format deals as JSON"""
        return json.dumps(deals, indent=2, ensure_ascii=False, default=str)
    
    def export_csv(self, deals: List[Dict[str, Any]], filepath: str) -> str:
        """Export deals to CSV file"""
        if not deals:
            return "No deals to export."
        
        fieldnames = [
            'deal_id', 'order_id', 'code', 'stock_name', 'trd_side',
            'qty', 'price', 'currency', 'create_time', 'deal_market',
            'counter_broker_id', 'counter_broker_name', 'status'
        ]
        
        with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for deal in deals:
                writer.writerow({k: deal.get(k, '') for k in fieldnames})
        
        return f"Exported {len(deals)} deals to: {filepath}"
    
    def generate_summary(self, deals: List[Dict[str, Any]]) -> str:
        """Generate summary statistics"""
        if not deals:
            return "No deals found."
        
        # Calculate statistics
        buy_deals = [d for d in deals if d.get('trd_side') == 'BUY']
        sell_deals = [d for d in deals if d.get('trd_side') == 'SELL']
        
        total_buy_qty = sum(d.get('qty', 0) for d in buy_deals)
        total_sell_qty = sum(d.get('qty', 0) for d in sell_deals)
        
        unique_stocks = sorted([str(s) for s in set(d.get('code') for d in deals) if s])
        markets = sorted([str(m) for m in set(d.get('deal_market') or d.get('trd_market') for d in deals) if m])
        
        # Format summary
        output = "\n"
        output += "="*60 + "\n"
        output += "FUTU Historical Deals Summary\n"
        output += "="*60 + "\n\n"
        
        output += f"Total Deals: {len(deals)}\n"
        output += f"  BUY:  {len(buy_deals)} deals (total qty: {total_buy_qty:,.2f})\n"
        output += f"  SELL: {len(sell_deals)} deals (total qty: {total_sell_qty:,.2f})\n\n"
        
        output += f"Unique Stocks: {len(unique_stocks)}\n"
        if len(unique_stocks) > 0:
            output += f"  Stocks: {', '.join(unique_stocks)}\n"
            
        if markets:
            output += f"Markets: {', '.join(markets)}\n"
        
        if deals:
            # Sort by time to find first and last
            sorted_deals = sorted(deals, key=lambda x: x.get('create_time', ''))
            first_deal = sorted_deals[0]
            last_deal = sorted_deals[-1]
            output += f"\nDate Range:\n"
            output += f"  First: {first_deal.get('create_time', 'N/A')}\n"
            output += f"  Last:  {last_deal.get('create_time', 'N/A')}\n"
        
        output += "\n" + "="*60 + "\n"
        
        return output


async def main():
    """Main entry point for the skill"""
    parser = argparse.ArgumentParser(
        description='FUTU Historical Deals Skill',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Query parameters
    parser.add_argument('--days', type=int, help='Number of days to look back (default: 30)')
    parser.add_argument('--start', type=str, help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, help='End date (YYYY-MM-DD)')
    parser.add_argument('--code', type=str, help='Stock code filter (e.g., HK.00700)')
    parser.add_argument('--market', type=str, choices=['HK', 'US', 'CN'], help='Market filter')
    parser.add_argument('--account', type=str, help='Account ID')
    parser.add_argument('--env', type=str, choices=['REAL', 'SIMULATE'], help='Trading environment (default: from config)')
    
    # Output parameters
    parser.add_argument('--format', type=str, default='table', 
                       choices=['json', 'csv', 'table'], help='Output format')
    parser.add_argument('--export', type=str, help='Export to file')
    parser.add_argument('--summary', action='store_true', help='Show summary only')
    
    args = parser.parse_args()
    
    # Calculate date range
    start = args.start
    end = args.end
    
    if args.days and not start and not end:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=args.days)
        start = start_date.strftime("%Y-%m-%d")
        end = end_date.strftime("%Y-%m-%d")
    
    # Initialize skill
    skill = FUTUDealsSkill()
    
    try:
        # Retrieve deals
        print("Retrieving historical deals...", file=sys.stderr)
        deals = await skill.get_deals(
            days=args.days,
            start=start,
            end=end,
            code=args.code,
            market=args.market,
            account=args.account,
            trd_env=args.env
        )
        
        # Generate output
        if args.summary:
            output = skill.generate_summary(deals)
            print(output)
        elif args.format == 'json':
            output = skill.format_json(deals)
            if args.export:
                with open(args.export, 'w', encoding='utf-8') as f:
                    f.write(output)
                print(f"Exported {len(deals)} deals to: {args.export}", file=sys.stderr)
            else:
                print(output)
        elif args.format == 'csv':
            if args.export:
                result = skill.export_csv(deals, args.export)
                print(result, file=sys.stderr)
            else:
                print("CSV format requires --export option", file=sys.stderr)
                sys.exit(1)
        else:  # table format
            output = skill.format_table(deals)
            if args.export:
                with open(args.export, 'w', encoding='utf-8') as f:
                    f.write(output)
                print(f"Exported {len(deals)} deals to: {args.export}", file=sys.stderr)
            else:
                print(output)
        
        return 0
        
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
