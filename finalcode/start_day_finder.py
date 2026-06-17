import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def analyze_daily_patterns(filepath='yjmob100k-d1.csv', sample_days=20):
    daily_counts = {}
    chunk_size = 1_000_000
    
    reader = pd.read_csv(
        filepath,
        dtype={'uid': 'uint32', 'd': 'uint8', 't': 'uint8', 'x': 'uint16', 'y': 'uint16'},
        chunksize=chunk_size
    )
    
    for chunk in reader:
        chunk = chunk[chunk['d'] < sample_days]
        if len(chunk) == 0:
            break
        day_counts = chunk.groupby('d').size()
        for day, count in day_counts.items():
            daily_counts[day] = daily_counts.get(day, 0) + count
    
    df = pd.DataFrame([{'day': d, 'count': c} for d, c in sorted(daily_counts.items())])
    
    if len(df) >= 14:
        results = []
        for start_weekday in range(7):
            weekday_days = [d for d in range(sample_days) if (d + start_weekday) % 7 not in [5, 6]]
            weekend_days = [d for d in range(sample_days) if (d + start_weekday) % 7 in [5, 6]]
            
            weekday_counts = df[df['day'].isin(weekday_days)]['count'].values
            weekend_counts = df[df['day'].isin(weekend_days)]['count'].values
            
            if len(weekday_counts) > 0 and len(weekend_counts) > 0:
                weekday_mean = weekday_counts.mean()
                weekend_mean = weekend_counts.mean()
                ratio = weekend_mean / weekday_mean
                
                weekday_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                results.append({
                    'start_day': weekday_names[start_weekday],
                    'start_weekday': start_weekday,
                    'weekday_mean': weekday_mean,
                    'weekend_mean': weekend_mean,
                    'weekend_ratio': ratio
                })
        
        results_df = pd.DataFrame(results)
        best = results_df.loc[results_df['weekend_ratio'].idxmin()]
        
        plt.figure(figsize=(14, 5))
        
        plt.subplot(1, 2, 1)
        plt.bar(df['day'], df['count'], alpha=0.7)
        start_wd = int(best['start_weekday'])
        weekend_days_best = [d for d in df['day'] if (d + start_wd) % 7 in [5, 6]]
        weekend_counts = df[df['day'].isin(weekend_days_best)]['count'].values
        plt.bar(weekend_days_best, weekend_counts, alpha=0.7, color='orange', label='Weekends')
        plt.xlabel('Day')
        plt.ylabel('Activity Count')
        plt.title(f'Daily Activity (Start: {best["start_day"]})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.bar(results_df['start_day'], results_df['weekend_ratio'], alpha=0.7)
        plt.axhline(y=1.0, color='r', linestyle='--', label='Equal Activity')
        plt.xlabel('Assumed Start Day')
        plt.ylabel('Weekend/Weekday Ratio')
        plt.title('Weekend/Weekday Ratio by Start Day')
        plt.xticks(rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('start_day_analysis.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        return int(best['start_weekday']), results_df
    
    return None, None

if __name__ == '__main__':
    start_weekday, results = analyze_daily_patterns('yjmob100k-d1.csv', sample_days=20)
    if start_weekday is not None:
        print(f"\nDataset starts on weekday: {start_weekday}")
        print(results.to_string(index=False))

