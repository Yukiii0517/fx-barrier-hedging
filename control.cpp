// Independent antithetic Monte Carlo check. No use of Python grids or fitted weights.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <cstdlib>
int main(int argc,char** argv) {
  const long n=argc==2?std::atol(argv[1]):1000000;
  if(n<1000) return 2;
  const double v=.1/std::sqrt(252.), drift=-.5*v*v, h=std::log(1.04);
  const double vanilla=std::erf(.1*std::sqrt(21./252.)/std::sqrt(8.));
  std::mt19937_64 gen(7121);
  std::normal_distribution<double> gaussian;
  double mean=0,ss=0,raw=0; long killed=0;
  for(long i=1;i<=n;++i) {
    double a=0,b=0;
    bool alive_a=true,alive_b=true;
    for(int t=1;t<=21;++t) {
      const double z=v*gaussian(gen);
      a+=drift+z; b+=drift-z;
      alive_a &= a<h; alive_b &= b<h;
    }
    killed+=!alive_a+!alive_b;
    double x=std::max(std::expm1(a),0.), y=std::max(std::expm1(b),0.);
    double val=.5*(x*alive_a+y*alive_b);
    raw+=val;
    // Small fixed control weight. Variance is computed across pairs.
    double u=val-.1*(.5*(x+y)-vanilla);
    double d=u-mean; mean+=d/i; ss+=d*(u-mean);
  }
  std::cout<<std::setprecision(12)<<"pairs,price_bp,se_bp,raw_bp,knockout_fraction,vanilla_bp\n"
    <<n<<","<<mean*1e4<<","<<1e4*std::sqrt(ss/(n*(n-1.)))<<","
    <<raw/n*1e4<<","<<killed/(2.*n)<<","<<vanilla*1e4<<"\n";
}
