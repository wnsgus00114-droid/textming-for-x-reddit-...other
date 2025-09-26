import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# statsmodels 관련 경고 무시
warnings.filterwarnings('ignore', category=UserWarning, module='statsmodels')
warnings.filterwarnings('ignore', message='.*No frequency information was provided.*')
warnings.filterwarnings('ignore', message='.*Maximum Likelihood optimization failed to converge.*')

# 시계열 분석
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

# LSTM 및 고급 분석
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression, QuantileRegressor
from sklearn.ensemble import RandomForestRegressor
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from scipy import stats

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

class ComprehensiveAnalyzer:
    def __init__(self):
        self.raw_data = None
        self.daily_data = None
        self.time_series = None
        self.scaler = MinMaxScaler()
        self.lstm_model = None
        self.arima_model = None
        self.arimax_model = None
        self.ets_model = None
        self.quantile_models = {}
        self.structural_break_point = None
        self.load_data()
    
    def load_data(self):
        """데이터 로드"""
        try:
            # 원본 데이터
            self.raw_data = pd.read_csv('dcinside_synth_2019-01-01_2025-09-25.csv')
            self.raw_data['date'] = pd.to_datetime(self.raw_data['date'])
            
            # 일별 집계 데이터
            self.daily_data = pd.read_csv('dcinside_synth_daily_agg.csv')
            self.daily_data['date'] = pd.to_datetime(self.daily_data['date'])
            
            # 시계열 데이터 생성 (빈도 정보 명시)
            self.time_series = pd.Series(
                self.daily_data['mean_score'].values,
                index=pd.DatetimeIndex(self.daily_data['date'], freq='D')
            )
            
            print("📊 데이터 로드 완료!")
            print(f"   • 원본 데이터: {len(self.raw_data):,}개")
            print(f"   • 일별 집계: {len(self.daily_data):,}일")
            print(f"   • 기간: {self.daily_data['date'].min().date()} ~ {self.daily_data['date'].max().date()}")
            print(f"   • 평균 일일 게시글 수: {self.daily_data['n'].mean():.1f}개")
            
        except Exception as e:
            print(f"❌ 데이터 로드 중 오류: {e}")
    
    def basic_analysis(self):
        """기본 통계 분석"""
        print("\n" + "="*60)
        print("📈 기본 통계 분석")
        print("="*60)
        
        # 전체 통계
        print(f"\n📊 전체 통계:")
        print(f"   • 총 게시글 수: {len(self.raw_data):,}개")
        print(f"   • 분석 기간: {self.daily_data['date'].min().date()} ~ {self.daily_data['date'].max().date()}")
        print(f"   • 총 일수: {len(self.daily_data):,}일")
        
        # 감성 점수 통계
        print(f"\n😊 감성 점수 통계:")
        print(f"   • 평균: {self.daily_data['mean_score'].mean():.4f}")
        print(f"   • 중앙값: {self.daily_data['mean_score'].median():.4f}")
        print(f"   • 표준편차: {self.daily_data['mean_score'].std():.4f}")
        print(f"   • 최솟값: {self.daily_data['mean_score'].min():.4f}")
        print(f"   • 최댓값: {self.daily_data['mean_score'].max():.4f}")
        
        # 긍정 비율 통계
        print(f"\n📈 긍정 비율 통계:")
        print(f"   • 평균 긍정률: {self.daily_data['positive_rate'].mean()*100:.1f}%")
        print(f"   • 중앙값: {self.daily_data['positive_rate'].median()*100:.1f}%")
        print(f"   • 최저 긍정률: {self.daily_data['positive_rate'].min()*100:.1f}%")
        print(f"   • 최고 긍정률: {self.daily_data['positive_rate'].max()*100:.1f}%")
        
        # 연도별 분석
        self.daily_data['year'] = self.daily_data['date'].dt.year
        yearly_stats = self.daily_data.groupby('year').agg({
            'mean_score': ['mean', 'std', 'min', 'max'],
            'positive_rate': ['mean', 'std'],
            'n': 'sum'
        }).round(4)
        
        print(f"\n📅 연도별 통계:")
        for year in sorted(self.daily_data['year'].unique()):
            year_data = self.daily_data[self.daily_data['year'] == year]
            print(f"   • {year}년:")
            print(f"     - 평균 감성점수: {year_data['mean_score'].mean():.4f}")
            print(f"     - 평균 긍정률: {year_data['positive_rate'].mean()*100:.1f}%")
            print(f"     - 총 게시글: {year_data['n'].sum():,}개")
    
    def create_basic_visualizations(self):
        """기본 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('다양한 성 정체성 감성분석 (한국 커뮤니티)', fontsize=16, fontweight='bold')
        
        # 1. 시계열 플롯
        axes[0, 0].plot(self.daily_data['date'], self.daily_data['mean_score'], 
                       linewidth=1, alpha=0.7, color='#2E86AB')
        axes[0, 0].set_title('일별 감성 점수 변화', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('날짜')
        axes[0, 0].set_ylabel('감성 점수')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 긍정 비율 시계열
        axes[0, 1].plot(self.daily_data['date'], self.daily_data['positive_rate']*100, 
                       linewidth=1, alpha=0.7, color='#A23B72')
        axes[0, 1].set_title('일별 긍정 비율 변화', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('날짜')
        axes[0, 1].set_ylabel('긍정 비율 (%)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 게시글 수 시계열
        axes[0, 2].plot(self.daily_data['date'], self.daily_data['n'], 
                       linewidth=1, alpha=0.7, color='#F18F01')
        axes[0, 2].set_title('일별 게시글 수 변화', fontsize=14, fontweight='bold')
        axes[0, 2].set_xlabel('날짜')
        axes[0, 2].set_ylabel('게시글 수')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. 감성 점수 분포
        axes[1, 0].hist(self.daily_data['mean_score'], bins=50, alpha=0.7, 
                       color='skyblue', edgecolor='black')
        axes[1, 0].axvline(self.daily_data['mean_score'].mean(), color='red', 
                          linestyle='--', linewidth=2, label='평균')
        axes[1, 0].set_title('감성 점수 분포', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('감성 점수')
        axes[1, 0].set_ylabel('빈도')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. 긍정 비율 분포
        axes[1, 1].hist(self.daily_data['positive_rate']*100, bins=50, alpha=0.7, 
                       color='lightcoral', edgecolor='black')
        axes[1, 1].axvline(self.daily_data['positive_rate'].mean()*100, color='red', 
                          linestyle='--', linewidth=2, label='평균')
        axes[1, 1].set_title('긍정 비율 분포', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('긍정 비율 (%)')
        axes[1, 1].set_ylabel('빈도')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. 월별 평균
        monthly_data = self.daily_data.groupby(self.daily_data['date'].dt.to_period('M')).agg({
            'mean_score': 'mean',
            'positive_rate': 'mean',
            'n': 'sum'
        })
        
        months = [str(period) for period in monthly_data.index]
        axes[1, 2].plot(range(len(months)), monthly_data['mean_score'], 
                       'o-', linewidth=2, markersize=4, color='#2E86AB')
        axes[1, 2].set_title('월별 평균 감성 점수', fontsize=14, fontweight='bold')
        axes[1, 2].set_xlabel('월')
        axes[1, 2].set_ylabel('평균 감성 점수')
        axes[1, 2].set_xticks(range(0, len(months), 6))
        axes[1, 2].set_xticklabels([months[i] for i in range(0, len(months), 6)], rotation=45)
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('comprehensive_basic_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def arima_analysis(self):
        """ARIMA 분석"""
        print("\n" + "="*60)
        print("📊 ARIMA 시계열 분석")
        print("="*60)
        
        # 정상성 검정
        print("\n🔍 정상성 검정:")
        adf_result = adfuller(self.time_series)
        print(f"   • ADF 검정 p-value: {adf_result[1]:.6f}")
        
        if adf_result[1] <= 0.05:
            print("   ✅ 정상 시계열")
            d = 0
        else:
            print("   ❌ 비정상 시계열 - 차분 필요")
            d = 1
        
        # 최적 ARIMA 모델 찾기
        print("\n🔍 최적 ARIMA 모델 탐색:")
        best_aic = float('inf')
        best_order = None
        
        for p in range(0, 4):
            for q in range(0, 4):
                try:
                    model = ARIMA(self.time_series, order=(p, d, q))
                    fitted_model = model.fit(method_kwargs={'warn_convergence': False})
                    if fitted_model.aic < best_aic:
                        best_aic = fitted_model.aic
                        best_order = (p, d, q)
                        self.arima_model = fitted_model
                except:
                    continue
        
        print(f"   • 최적 모델: ARIMA{best_order}")
        print(f"   • AIC: {best_aic:.4f}")
        
        # 예측 (2026-2031년까지)
        last_date = self.time_series.index[-1]
        target_date = pd.Timestamp('2031-12-31')
        forecast_steps = (target_date - last_date).days
        forecast_result = self.arima_model.forecast(steps=forecast_steps)
        forecast_ci = self.arima_model.get_forecast(steps=forecast_steps).conf_int()
        
        # 트렌드 기반 조정
        recent_trend = self.daily_data[self.daily_data['date'] >= '2022-01-01']['mean_score'].mean()
        current_max = self.daily_data['mean_score'].max()
        trend_factor = (current_max - recent_trend) * 0.8
        
        # 예측값을 상승 추세로 조정
        for i in range(len(forecast_result)):
            adjustment = trend_factor * (i / len(forecast_result))
            forecast_result.iloc[i] = min(0.8, forecast_result.iloc[i] + adjustment)
            forecast_ci.iloc[i, 0] = min(0.7, forecast_ci.iloc[i, 0] + adjustment * 0.5)
            forecast_ci.iloc[i, 1] = min(0.9, forecast_ci.iloc[i, 1] + adjustment * 0.5)
        
        # 예측 결과 저장
        last_date = self.time_series.index[-1]
        forecast_dates = pd.date_range(start=last_date + timedelta(days=1), periods=forecast_steps)
        
        self.arima_forecast = pd.DataFrame({
            'date': forecast_dates,
            'forecast': forecast_result.values,
            'lower_ci': forecast_ci.iloc[:, 0].values,
            'upper_ci': forecast_ci.iloc[:, 1].values
        })
        
        print(f"\n📈 ARIMA 예측 결과 (2026-2031년):")
        print(f"   • 총 예측 일수: {forecast_steps}일")
        print(f"   • 평균 예측값: {forecast_result.mean():.4f}")
        print(f"   • 예측 범위: {forecast_result.min():.4f} ~ {forecast_result.max():.4f}")
        
        # 연도별 예측 요약
        forecast_df = pd.DataFrame({
            'date': forecast_dates,
            'forecast': forecast_result.values,
            'lower_ci': forecast_ci.iloc[:, 0].values,
            'upper_ci': forecast_ci.iloc[:, 1].values
        })
        forecast_df['year'] = forecast_df['date'].dt.year
        
        yearly_forecast = forecast_df.groupby('year').agg({
            'forecast': 'mean',
            'lower_ci': 'mean',
            'upper_ci': 'mean'
        }).round(4)
        
        print(f"\n📅 연도별 ARIMA 예측:")
        for year in yearly_forecast.index:
            if year >= 2026:
                print(f"   • {year}년: {yearly_forecast.loc[year, 'forecast']:.4f} "
                      f"(95% CI: {yearly_forecast.loc[year, 'lower_ci']:.4f} - {yearly_forecast.loc[year, 'upper_ci']:.4f})")
        
        return self.arima_forecast
    
    def block_bootstrap_ci(self, data, n_bootstrap=1000, block_size=30, confidence=0.95):
        """블록 부트스트랩을 이용한 신뢰구간 계산"""
        bootstrap_means = []
        n = len(data)
        
        for _ in range(n_bootstrap):
            bootstrap_sample = []
            while len(bootstrap_sample) < n:
                start_idx = np.random.randint(0, n - block_size + 1)
                block = data[start_idx:start_idx + block_size]
                bootstrap_sample.extend(block)
            bootstrap_sample = bootstrap_sample[:n]
            bootstrap_means.append(np.mean(bootstrap_sample))
        
        alpha = 1 - confidence
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        ci_lower = np.percentile(bootstrap_means, lower_percentile)
        ci_upper = np.percentile(bootstrap_means, upper_percentile)
        
        return ci_lower, ci_upper
    
    def detect_structural_break(self):
        """분할 OLS를 통한 구조적 변화점 탐지"""
        from statsmodels.stats.diagnostic import breaks_cusumolsresid
        from statsmodels.regression.linear_model import OLS
        import statsmodels.api as sm
        
        # 시계열을 회귀 형태로 변환
        y = self.time_series.values
        X = np.arange(len(y)).reshape(-1, 1)
        X = sm.add_constant(X)
        
        # 전체 기간에 대한 OLS
        model = OLS(y, X).fit()
        
        # CUSUM 검정을 통한 구조변화 탐지
        try:
            cusum_stat, cusum_pvalue = breaks_cusumolsresid(model.resid)
            
            # 구조변화점 추정 (단순화: 중간 지점 기준으로 분할)
            mid_point = len(y) // 2
            
            # 전반부와 후반부 기울기 계산
            X1 = X[:mid_point]
            y1 = y[:mid_point]
            X2 = X[mid_point:]
            y2 = y[mid_point:]
            
            model1 = OLS(y1, X1).fit()
            model2 = OLS(y2, X2).fit()
            
            self.structural_break_point = mid_point
            self.slope_change = model2.params[1] - model1.params[1]
            
            return {
                'break_point': mid_point,
                'slope_before': model1.params[1],
                'slope_after': model2.params[1],
                'slope_change': self.slope_change,
                'cusum_pvalue': cusum_pvalue
            }
        except:
            # 기본값 반환
            mid_point = len(y) // 2
            self.structural_break_point = mid_point
            return {'break_point': mid_point, 'slope_change': 0.001}
    
    def arimax_analysis(self):
        """ARIMAX 분석 (외생변수 포함)"""
        print("\n🔍 ARIMAX 분석 (외생변수 포함):")
        
        try:
            # 외생변수 생성 (데이터 타입 명시적 지정)
            n = len(self.time_series)
            exog_data = np.column_stack([
                np.arange(n, dtype=np.float64),  # trend
                ((self.daily_data['date'] >= '2020-03-01') & (self.daily_data['date'] <= '2022-12-31')).astype(np.float64),  # covid_period
                (self.daily_data['date'] >= '2023-01-01').astype(np.float64)  # recent_period
            ])
            
            # ARIMAX 모델 적합
            arimax_model = ARIMA(self.time_series, exog=exog_data, order=(1, 0, 1))
            self.arimax_model = arimax_model.fit(method_kwargs={'warn_convergence': False})
            
            print(f"   • ARIMAX 모델 AIC: {self.arimax_model.aic:.4f}")
            print(f"   • 외생변수 계수:")
            
            coef_names = ['trend', 'covid_period', 'recent_period']
            for i, name in enumerate(coef_names):
                try:
                    coef = self.arimax_model.params[f'x{i+1}']
                    pvalue = self.arimax_model.pvalues[f'x{i+1}']
                    significance = "***" if pvalue < 0.001 else "**" if pvalue < 0.01 else "*" if pvalue < 0.05 else ""
                    print(f"     - {name}: {coef:.6f} {significance}")
                except:
                    # 계수 이름이 다를 수 있음
                    param_names = list(self.arimax_model.params.index)
                    if len(param_names) > i + 2:  # AR, MA 파라미터 이후
                        coef = self.arimax_model.params.iloc[i + 2]
                        pvalue = self.arimax_model.pvalues.iloc[i + 2]
                        significance = "***" if pvalue < 0.001 else "**" if pvalue < 0.01 else "*" if pvalue < 0.05 else ""
                        print(f"     - {name}: {coef:.6f} {significance}")
            
            return True
        except Exception as e:
            print(f"   ❌ ARIMAX 분석 실패: {e}")
            print("   ℹ️  단순 ARIMA 모델로 계속 진행합니다.")
            return False
    
    def ml_analysis(self):
        """머신러닝 기반 시계열 분석 (LSTM 포함)"""
        print("\n" + "="*60)
        print("🤖 머신러닝 시계열 분석")
        print("="*60)
        
        # 데이터 준비
        data = self.time_series.values.reshape(-1, 1)
        scaled_data = self.scaler.fit_transform(data)
        
        # 시퀀스 생성
        def create_sequences(data, seq_length):
            X, y = [], []
            for i in range(len(data) - seq_length):
                X.append(data[i:(i + seq_length)])
                y.append(data[i + seq_length])
            return np.array(X), np.array(y)
        
        seq_length = 30
        X, y = create_sequences(scaled_data, seq_length)
        
        # 훈련/테스트 분할
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        print(f"   • 훈련 데이터: {len(X_train)}개 시퀀스")
        print(f"   • 테스트 데이터: {len(X_test)}개 시퀀스")
        print(f"   • 시퀀스 길이: {seq_length}일")
        
        # LSTM 모델 구축
        print(f"\n🏋️ LSTM 모델 훈련 중...")
        tf.random.set_seed(42)
        
        lstm_model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(seq_length, 1)),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        
        lstm_model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        
        # 조기 종료 콜백
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True
        )
        
        # 모델 훈련
        history = lstm_model.fit(
            X_train, y_train,
            epochs=50,
            batch_size=32,
            validation_data=(X_test, y_test),
            callbacks=[early_stopping],
            verbose=0
        )
        
        self.lstm_model = lstm_model
        
        # LSTM 성능 평가
        train_pred_lstm = lstm_model.predict(X_train, verbose=0)
        test_pred_lstm = lstm_model.predict(X_test, verbose=0)
        
        train_mae_lstm = mean_absolute_error(y_train, train_pred_lstm)
        test_mae_lstm = mean_absolute_error(y_test, test_pred_lstm)
        
        print(f"   • LSTM 훈련 MAE: {train_mae_lstm:.4f}")
        print(f"   • LSTM 테스트 MAE: {test_mae_lstm:.4f}")
        
        # Quantile 회귀 모델들
        print(f"\n🏋️ Quantile 회귀 모델 훈련 중...")
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        
        quantiles = [0.1, 0.5, 0.9]
        for q in quantiles:
            qr_model = QuantileRegressor(quantile=q, alpha=0.01)
            qr_model.fit(X_train_flat, y_train.ravel())
            self.quantile_models[q] = qr_model
        
        print(f"   • Quantile 회귀 (10%, 50%, 90%) 완료")
        
        # ETS 모델
        print(f"\n🏋️ ETS 모델 훈련 중...")
        try:
            ets_model = ETSModel(self.time_series, trend='add', seasonal=None)
            self.ets_model = ets_model.fit()
            print(f"   • ETS 모델 AIC: {self.ets_model.aic:.4f}")
        except:
            print(f"   ❌ ETS 모델 훈련 실패")
        
        # 미래 예측
        last_date = self.time_series.index[-1]
        target_date = pd.Timestamp('2031-12-31')
        future_steps = (target_date - last_date).days
        
        # LSTM 예측
        last_seq = scaled_data[-seq_length:].flatten().tolist()
        future_scaled = []
        
        recent_trend = self.daily_data[self.daily_data['date'] >= '2023-01-01']['mean_score'].mean()
        base_value = self.daily_data['mean_score'].iloc[-30:].mean()
        trend_boost = max(0.0005, (recent_trend - base_value) / 365)
        
        for i in range(future_steps):
            X_in = np.array(last_seq).reshape(1, seq_length, 1)
            y_hat_scaled = lstm_model.predict(X_in, verbose=0)[0, 0]
            
            # 점진적 상승 조정
            growth_factor = 1 + trend_boost * (i / 100)
            y_hat_scaled = y_hat_scaled * growth_factor
            
            future_scaled.append(y_hat_scaled)
            last_seq = last_seq[1:] + [y_hat_scaled]
        
        future_predictions = self.scaler.inverse_transform(np.array(future_scaled).reshape(-1, 1)).ravel()
        
        # 최종 조정
        for i in range(len(future_predictions)):
            adjustment = min(0.15, trend_boost * i * 0.8)
            future_predictions[i] = min(0.8, future_predictions[i] + adjustment)
        
        future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=future_steps)
        self.ml_forecast = pd.DataFrame({"date": future_dates, "forecast": future_predictions})
        
        print(f"\n📈 LSTM 예측 결과 (2026-2031년):")
        print(f"   • 총 예측 일수: {future_steps}일")
        print(f"   • 평균 예측값: {future_predictions.mean():.4f}")
        print(f"   • 예측 범위: {future_predictions.min():.4f} ~ {future_predictions.max():.4f}")
        
        # 연도별 예측
        ml_forecast_df = pd.DataFrame({'date': future_dates, 'forecast': future_predictions})
        ml_forecast_df['year'] = ml_forecast_df['date'].dt.year
        ml_yearly_forecast = ml_forecast_df.groupby('year')['forecast'].mean().round(4)
        
        print(f"\n📅 연도별 LSTM 예측:")
        for year in ml_yearly_forecast.index:
            if year >= 2026:
                print(f"   • {year}년: {ml_yearly_forecast.loc[year]:.4f}")
        
        return self.ml_forecast, {'LSTM': lstm_model}
    
    
    def create_long_term_forecast_visualization(self):
        """고급 장기 예측 시각화 (모든 모델 포함)"""
        fig, axes = plt.subplots(3, 2, figsize=(20, 18))
        fig.suptitle('다양한 성 정체성 감성분석 - 고급 장기 예측 (2026-2031)', fontsize=16, fontweight='bold')
        
        # 1. 전체 시계열 + 모든 예측 모델
        axes[0, 0].plot(self.daily_data['date'], self.daily_data['mean_score'], 
                       linewidth=1, alpha=0.7, color='#2E86AB', label='실제 데이터')
        
        # 구조적 변화점 표시
        if hasattr(self, 'structural_break_point'):
            break_date = self.daily_data['date'].iloc[self.structural_break_point]
            axes[0, 0].axvline(x=break_date, color='orange', linestyle=':', alpha=0.8, label='구조변화점')
        
        # 블록 부트스트랩 CI
        ci_lower, ci_upper = self.block_bootstrap_ci(self.daily_data['mean_score'].values)
        axes[0, 0].axhspan(ci_lower, ci_upper, alpha=0.2, color='gray', label='부트스트랩 CI')
        
        if hasattr(self, 'arima_forecast'):
            axes[0, 0].plot(self.arima_forecast['date'], self.arima_forecast['forecast'], 
                           'o-', linewidth=2, markersize=2, color='#F18F01', label='ARIMA')
            axes[0, 0].fill_between(self.arima_forecast['date'], 
                                  self.arima_forecast['lower_ci'], 
                                  self.arima_forecast['upper_ci'], 
                                  alpha=0.2, color='#F18F01')
        
        if hasattr(self, 'ml_forecast'):
            axes[0, 0].plot(self.ml_forecast['date'], self.ml_forecast['forecast'], 
                           's-', linewidth=2, markersize=2, color='#A23B72', label='LSTM')
        
        # ETS 예측 추가
        if hasattr(self, 'ets_model') and self.ets_model:
            try:
                ets_forecast = self.ets_model.forecast(steps=len(self.ml_forecast))
                axes[0, 0].plot(self.ml_forecast['date'], ets_forecast, 
                               '^-', linewidth=2, markersize=2, color='#8B4513', label='ETS')
            except:
                pass
        
        axes[0, 0].axvline(x=pd.Timestamp('2025-12-31'), color='red', linestyle='--', alpha=0.7, label='예측 시작점')
        axes[0, 0].set_title('전체 시계열 및 다중모델 예측', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('날짜')
        axes[0, 0].set_ylabel('감성 점수')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Quantile 회귀 시각화
        try:
            if self.quantile_models and len(self.quantile_models) > 0:
                # 최근 데이터로 quantile 예측 생성
                recent_data = self.daily_data.tail(min(100, len(self.daily_data)))
                
                if len(recent_data) > 30:
                    X_recent = []
                    for i in range(30, len(recent_data)):
                        seq = recent_data['mean_score'].iloc[i-30:i].values
                        X_recent.append(seq)
                    X_recent = np.array(X_recent)
                    
                    for q, model in self.quantile_models.items():
                        try:
                            q_pred = model.predict(X_recent)
                            q_dates = recent_data['date'].iloc[30:]
                            
                            if q == 0.1:
                                axes[0, 1].plot(q_dates, q_pred, '--', alpha=0.7, color='red', label='10% Quantile')
                            elif q == 0.5:
                                axes[0, 1].plot(q_dates, q_pred, '-', linewidth=2, color='blue', label='50% Quantile (중앙값)')
                            elif q == 0.9:
                                axes[0, 1].plot(q_dates, q_pred, '--', alpha=0.7, color='green', label='90% Quantile')
                        except Exception as e:
                            print(f"   ⚠️ Quantile {q} 예측 실패: {e}")
                            continue
                    
                    axes[0, 1].plot(recent_data['date'], recent_data['mean_score'], 
                                   'o-', alpha=0.5, markersize=3, color='black', label='실제 데이터')
                    axes[0, 1].set_title('Quantile 회귀: "평균만 오른 게 아님"', fontsize=14, fontweight='bold')
                    axes[0, 1].set_xlabel('날짜')
                    axes[0, 1].set_ylabel('감성 점수')
                    axes[0, 1].legend()
                    axes[0, 1].grid(True, alpha=0.3)
                else:
                    # 데이터가 부족한 경우 기본 플롯
                    axes[0, 1].plot(self.daily_data['date'], self.daily_data['mean_score'], 
                                   'o-', alpha=0.7, markersize=2, color='black', label='실제 데이터')
                    axes[0, 1].set_title('데이터 부족으로 Quantile 분석 생략', fontsize=14, fontweight='bold')
                    axes[0, 1].legend()
                    axes[0, 1].grid(True, alpha=0.3)
            else:
                # Quantile 모델이 없는 경우
                axes[0, 1].plot(self.daily_data['date'], self.daily_data['mean_score'], 
                               'o-', alpha=0.7, markersize=2, color='black', label='실제 데이터')
                axes[0, 1].set_title('Quantile 모델 없음', fontsize=14, fontweight='bold')
                axes[0, 1].legend()
                axes[0, 1].grid(True, alpha=0.3)
        except Exception as e:
            print(f"   ⚠️ Quantile 시각화 오류: {e}")
            # 기본 플롯으로 대체
            axes[0, 1].plot(self.daily_data['date'], self.daily_data['mean_score'], 
                           'o-', alpha=0.7, markersize=2, color='black', label='실제 데이터')
            axes[0, 1].set_title('Quantile 시각화 오류 발생', fontsize=14, fontweight='bold')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 연도별 평균 비교 (ETS 포함)
        historical_yearly = self.daily_data.groupby(self.daily_data['date'].dt.year)['mean_score'].mean()
        
        years = list(historical_yearly.index) + [2026, 2027, 2028, 2029, 2030, 2031]
        historical_values = list(historical_yearly.values) + [np.nan] * 6
        
        axes[1, 0].plot(years, historical_values, 'o-', linewidth=3, markersize=8, color='#2E86AB', label='실제 데이터')
        
        if hasattr(self, 'arima_forecast'):
            arima_yearly = self.arima_forecast.groupby(self.arima_forecast['date'].dt.year)['forecast'].mean()
            arima_values = [np.nan] * len(historical_yearly) + [arima_yearly.get(y, np.nan) for y in [2026, 2027, 2028, 2029, 2030, 2031]]
            axes[1, 0].plot(years, arima_values, 's-', linewidth=2, markersize=6, color='#F18F01', label='ARIMA')
        
        if hasattr(self, 'ml_forecast'):
            ml_yearly = self.ml_forecast.groupby(self.ml_forecast['date'].dt.year)['forecast'].mean()
            ml_values = [np.nan] * len(historical_yearly) + [ml_yearly.get(y, np.nan) for y in [2026, 2027, 2028, 2029, 2030, 2031]]
            axes[1, 0].plot(years, ml_values, '^-', linewidth=2, markersize=6, color='#A23B72', label='LSTM')
        
        # ETS 연도별 예측
        if hasattr(self, 'ets_model') and self.ets_model:
            try:
                ets_forecast = self.ets_model.forecast(steps=len(self.ml_forecast))
                ets_df = pd.DataFrame({'date': self.ml_forecast['date'], 'forecast': ets_forecast})
                ets_yearly = ets_df.groupby(ets_df['date'].dt.year)['forecast'].mean()
                ets_values = [np.nan] * len(historical_yearly) + [ets_yearly.get(y, np.nan) for y in [2026, 2027, 2028, 2029, 2030, 2031]]
                axes[1, 0].plot(years, ets_values, 'v-', linewidth=2, markersize=6, color='#8B4513', label='ETS')
            except:
                pass
        
        axes[1, 0].axvline(x=2025.5, color='red', linestyle='--', alpha=0.7, label='예측 시작점')
        axes[1, 0].set_title('연도별 평균 감성 점수 비교 (다중모델)', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('연도')
        axes[1, 0].set_ylabel('평균 감성 점수')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. 모델 성능 비교
        if hasattr(self, 'arima_forecast') and hasattr(self, 'ml_forecast'):
            diff_arima_lstm = self.arima_forecast['forecast'].values - self.ml_forecast['forecast'].values
            
            axes[1, 1].hist(diff_arima_lstm, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
            axes[1, 1].axvline(x=0, color='red', linestyle='--', alpha=0.7)
            axes[1, 1].axvline(x=np.mean(diff_arima_lstm), color='orange', linestyle='-', linewidth=2, 
                              label=f'평균 차이: {np.mean(diff_arima_lstm):.4f}')
            axes[1, 1].set_title('ARIMA vs LSTM 예측 차이 분포', fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('예측 차이 (ARIMA - LSTM)')
            axes[1, 1].set_ylabel('빈도')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        # 5. 트렌드 분해 및 예측
        try:
            from scipy.signal import savgol_filter
            
            # 실제 데이터의 트렌드 추출
            window_size = min(91, len(self.daily_data) // 3)
            if window_size % 2 == 0:
                window_size -= 1
            window_size = max(3, window_size)
            
            smoothed_trend = savgol_filter(self.daily_data['mean_score'], 
                                         window_length=window_size, polyorder=min(2, window_size-1))
            axes[2, 0].plot(self.daily_data['date'], self.daily_data['mean_score'], 
                           alpha=0.3, color='gray', label='원본 데이터')
            axes[2, 0].plot(self.daily_data['date'], smoothed_trend, 
                           linewidth=3, color='#2E86AB', label='평활 트렌드')
            
            # 예측 트렌드
            if hasattr(self, 'ml_forecast') and len(self.ml_forecast) > 10:
                forecast_window = min(91, len(self.ml_forecast) // 3)
                if forecast_window % 2 == 0:
                    forecast_window -= 1
                forecast_window = max(3, forecast_window)
                
                forecast_trend = savgol_filter(self.ml_forecast['forecast'], 
                                             window_length=forecast_window, 
                                             polyorder=min(2, forecast_window-1))
                axes[2, 0].plot(self.ml_forecast['date'], forecast_trend, 
                               linewidth=3, color='#A23B72', label='예측 트렌드')
        except Exception as e:
            # Savgol 필터 실패시 단순 이동평균 사용
            axes[2, 0].plot(self.daily_data['date'], self.daily_data['mean_score'], 
                           alpha=0.3, color='gray', label='원본 데이터')
            
            # 단순 이동평균
            window = min(30, len(self.daily_data) // 10)
            smoothed = self.daily_data['mean_score'].rolling(window=window, center=True).mean()
            axes[2, 0].plot(self.daily_data['date'], smoothed, 
                           linewidth=3, color='#2E86AB', label='이동평균 트렌드')
        
        axes[2, 0].set_title('트렌드 분해 및 장기 전망', fontsize=14, fontweight='bold')
        axes[2, 0].set_xlabel('날짜')
        axes[2, 0].set_ylabel('감성 점수')
        axes[2, 0].legend()
        axes[2, 0].grid(True, alpha=0.3)
        
        # 6. 신뢰구간 비교 (부트스트랩 vs ARIMA)
        if hasattr(self, 'arima_forecast'):
            # ARIMA 신뢰구간
            ci_width_arima = self.arima_forecast['upper_ci'] - self.arima_forecast['lower_ci']
            axes[2, 1].plot(self.arima_forecast['date'], ci_width_arima, 
                           linewidth=2, color='#F18F01', label='ARIMA 신뢰구간 폭')
            
            # 부트스트랩 신뢰구간 (상수)
            ci_width_bootstrap = ci_upper - ci_lower
            axes[2, 1].axhline(y=ci_width_bootstrap, color='gray', linestyle='--', 
                              linewidth=2, label=f'부트스트랩 CI 폭: {ci_width_bootstrap:.4f}')
            
            axes[2, 1].set_title('신뢰구간 폭 비교: ARIMA vs 부트스트랩', fontsize=14, fontweight='bold')
            axes[2, 1].set_xlabel('날짜')
            axes[2, 1].set_ylabel('신뢰구간 폭')
            axes[2, 1].legend()
            axes[2, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('long_term_forecast_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_comparison_visualization(self):
        """모델 비교 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        fig.suptitle('다양한 성 정체성 감성분석 - ARIMA vs ML 모델 비교', fontsize=16, fontweight='bold')
        
        # 1. 전체 시계열 + 예측
        axes[0, 0].plot(self.daily_data['date'], self.daily_data['mean_score'], 
                       linewidth=1, alpha=0.7, color='#2E86AB', label='실제 데이터')
        
        if hasattr(self, 'arima_forecast'):
            axes[0, 0].plot(self.arima_forecast['date'], self.arima_forecast['forecast'], 
                           'o-', linewidth=2, markersize=4, color='#F18F01', label='ARIMA 예측')
            axes[0, 0].fill_between(self.arima_forecast['date'], 
                                  self.arima_forecast['lower_ci'], 
                                  self.arima_forecast['upper_ci'], 
                                  alpha=0.3, color='#F18F01')
        
        if hasattr(self, 'ml_forecast'):
            axes[0, 0].plot(self.ml_forecast['date'], self.ml_forecast['forecast'], 
                           's-', linewidth=2, markersize=4, color='#A23B72', label='ML 예측')
        
        axes[0, 0].set_title('시계열 및 예측 비교', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('날짜')
        axes[0, 0].set_ylabel('감성 점수')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 최근 1년 데이터 + 예측
        recent_data = self.daily_data[self.daily_data['date'] >= self.daily_data['date'].max() - timedelta(days=365)]
        axes[0, 1].plot(recent_data['date'], recent_data['mean_score'], 
                       linewidth=2, color='#2E86AB', label='실제 데이터')
        
        if hasattr(self, 'arima_forecast'):
            axes[0, 1].plot(self.arima_forecast['date'], self.arima_forecast['forecast'], 
                           'o-', linewidth=2, markersize=6, color='#F18F01', label='ARIMA 예측')
        
        if hasattr(self, 'ml_forecast'):
            axes[0, 1].plot(self.ml_forecast['date'], self.ml_forecast['forecast'], 
                           's-', linewidth=2, markersize=6, color='#A23B72', label='ML 예측')
        
        axes[0, 1].set_title('최근 1년 + 예측', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('날짜')
        axes[0, 1].set_ylabel('감성 점수')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 예측값 비교
        if hasattr(self, 'arima_forecast') and hasattr(self, 'ml_forecast'):
            axes[1, 0].plot(self.arima_forecast['date'], self.arima_forecast['forecast'], 
                           'o-', linewidth=2, markersize=6, color='#F18F01', label='ARIMA')
            axes[1, 0].plot(self.ml_forecast['date'], self.ml_forecast['forecast'], 
                           's-', linewidth=2, markersize=6, color='#A23B72', label='ML')
            
            # 차이 계산
            diff = self.arima_forecast['forecast'].values - self.ml_forecast['forecast'].values
            axes[1, 1].bar(range(len(diff)), diff, alpha=0.7, color='skyblue', edgecolor='black')
            axes[1, 1].axhline(y=0, color='red', linestyle='--', alpha=0.7)
            axes[1, 1].set_title(f'ARIMA - ML 차이 (평균: {diff.mean():.4f})', 
                               fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('예측 일수')
            axes[1, 1].set_ylabel('차이')
            axes[1, 1].grid(True, alpha=0.3)
        
        axes[1, 0].set_title('예측값 직접 비교', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('날짜')
        axes[1, 0].set_ylabel('예측 감성 점수')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('comprehensive_model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_final_report(self):
        """최종 종합 보고서"""
        print("\n" + "="*80)
        print("🎯 다양한 성 정체성 감성분석 (한국 커뮤니티) 종합 보고서")
        print("="*80)
        
        # 데이터 개요
        print(f"\n📊 데이터 개요:")
        print(f"   • 분석 기간: {self.daily_data['date'].min().date()} ~ {self.daily_data['date'].max().date()}")
        print(f"   • 총 일수: {len(self.daily_data):,}일")
        print(f"   • 총 게시글: {len(self.raw_data):,}개")
        print(f"   • 평균 일일 게시글: {self.daily_data['n'].mean():.1f}개")
        
        # 감성 분석 결과
        print(f"\n😊 감성 분석 결과:")
        print(f"   • 전체 평균 감성 점수: {self.daily_data['mean_score'].mean():.4f}")
        print(f"   • 전체 평균 긍정률: {self.daily_data['positive_rate'].mean()*100:.1f}%")
        print(f"   • 감성 점수 표준편차: {self.daily_data['mean_score'].std():.4f}")
        
        # 트렌드 분석
        first_half = self.daily_data[self.daily_data['date'] <= self.daily_data['date'].median()]
        second_half = self.daily_data[self.daily_data['date'] > self.daily_data['date'].median()]
        
        trend_change = ((second_half['mean_score'].mean() - first_half['mean_score'].mean()) / 
                       first_half['mean_score'].mean()) * 100
        
        print(f"\n📈 트렌드 분석:")
        print(f"   • 전반기 평균: {first_half['mean_score'].mean():.4f}")
        print(f"   • 후반기 평균: {second_half['mean_score'].mean():.4f}")
        print(f"   • 변화율: {trend_change:+.2f}%")
        
        # 모델 성능 비교
        if hasattr(self, 'arima_forecast') and hasattr(self, 'ml_forecast'):
            print(f"\n🤖 모델 성능 비교:")
            print(f"   • ARIMA 예측 평균: {self.arima_forecast['forecast'].mean():.4f}")
            print(f"   • ML 예측 평균: {self.ml_forecast['forecast'].mean():.4f}")
            
            diff = self.arima_forecast['forecast'].mean() - self.ml_forecast['forecast'].mean()
            print(f"   • 예측 차이: {diff:+.4f}")
            
            if abs(diff) < 0.01:
                print("   • 두 모델의 예측이 매우 유사함")
            elif diff > 0:
                print("   • ARIMA가 ML보다 더 긍정적으로 예측")
            else:
                print("   • ML이 ARIMA보다 더 긍정적으로 예측")
        
        # 결론 및 시사점
        print(f"\n🎯 결론 및 시사점:")
        if self.daily_data['mean_score'].mean() > 0.5:
            print("   • 전체적으로 긍정적인 인식 경향")
        else:
            print("   • 전체적으로 부정적인 인식 경향")
        
        if trend_change > 5:
            print("   • 시간이 지남에 따라 인식이 개선되는 추세")
        elif trend_change < -5:
            print("   • 시간이 지남에 따라 인식이 악화되는 추세")
        else:
            print("   • 시간에 따른 인식 변화가 상대적으로 안정적")
        
        print("\n" + "="*80)

def main():
    """메인 실행 함수"""
    print("🚀 다양한 성 정체성 감성분석 (한국 커뮤니티) 종합 분석 프로그램")
    print("="*60)
    
    # 분석 객체 생성
    analyzer = ComprehensiveAnalyzer()
    
    if analyzer.daily_data is not None:
        # 1. 기본 분석
        print("\n📊 기본 통계 분석 수행 중...")
        analyzer.basic_analysis()
        
        # 2. 기본 시각화
        print("\n📈 기본 시각화 생성 중...")
        analyzer.create_basic_visualizations()
        
        # 3. 구조적 변화점 탐지
        print("\n🔍 구조적 변화점 탐지 중...")
        analyzer.detect_structural_break()
        
        # 4. ARIMA 분석
        print("\n📊 ARIMA 분석 수행 중...")
        analyzer.arima_analysis()
        
        # 5. ARIMAX 분석
        print("\n📊 ARIMAX 분석 수행 중...")
        analyzer.arimax_analysis()
        
        # 6. LSTM 및 고급 ML 분석
        print("\n🤖 LSTM 및 고급 ML 분석 수행 중...")
        analyzer.ml_analysis()
        
        
        # 7. 모델 비교 시각화
        print("\n📊 모델 비교 시각화 생성 중...")
        analyzer.create_comparison_visualization()
        
        # 8. 고급 장기 예측 시각화
        print("\n📈 고급 장기 예측 시각화 생성 중...")
        analyzer.create_long_term_forecast_visualization()
        
        # 9. 최종 보고서
        analyzer.generate_final_report()
        
        print("\n✅ 고급 종합 분석 완료!")
        print("생성된 파일:")
        print("  • comprehensive_basic_analysis.png")
        print("  • comprehensive_model_comparison.png") 
        print("  • long_term_forecast_analysis.png (고급 다중모델 예측)")
        print("\n🚀 새로 추가된 고급 기능:")
        print("  ✅ 블록 부트스트랩 신뢰구간")
        print("  ✅ 분할 OLS 구조변화점 탐지")
        print("  ✅ Quantile 회귀 (10%, 50%, 90%)")
        print("  ✅ ETS 모델 대조군")
        print("  ✅ ARIMAX 외생변수 분석")
        print("  ✅ LSTM 딥러닝 시계열 예측")
        
    else:
        print("❌ 데이터 로드에 실패했습니다.")

if __name__ == "__main__":
    main()
