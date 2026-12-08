#pragma once
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
#include <array>
#include <vector>
namespace optimization {
struct RouteMove {int kind=0;std::size_t a=0,i=0,b=0,j=0;};
using Routes=std::vector<std::vector<std::size_t>>;
inline void apply_move(Routes& routes,RouteMove move) {
    auto [kind,a,i,b,j]=move;
    if(kind==1)std::reverse(routes[a].begin()+i,routes[a].begin()+j+1);
    else if(kind==2)std::swap(routes[a][i],routes[b][j]);
    else if(kind==3){auto x=routes[a][i];routes[a].erase(routes[a].begin()+i);routes[b].insert(routes[b].begin()+j,x);}
}
template<class Distance> carrier::Real edge_delta(const Routes& routes,RouteMove move,Distance distance) {
    using carrier::Real;
    auto [kind,a,i,b,j]=move;if(!kind)return Real(0);
    auto node=[&](std::size_t r,std::size_t k){return k==0||k>routes[r].size()?std::size_t(0):routes[r][k-1];};
    auto x=routes[a][i],prev=node(a,i),next=node(a,i+2);
    if(kind==1){auto y=routes[a][j],after=node(a,j+2);return Real(distance(prev,y)+distance(x,after)-distance(prev,x)-distance(y,after));}
    if(kind==2) {
        auto y=routes[b][j];Real delta=0;
        if(a==b) {
            std::array<std::size_t,4> edges{i,i+1,j,j+1};std::sort(edges.begin(),edges.end());
            auto changed=[&](std::size_t k){return k==i+1?y:k==j+1?x:node(a,k);};
            for(std::size_t e=0;e<edges.size();++e)if(e==0||edges[e]!=edges[e-1]) {
                auto k=edges[e];delta+=distance(changed(k),changed(k+1))-distance(node(a,k),node(a,k+1));
            }
        }else {auto p=node(b,j),n=node(b,j+2);delta=distance(prev,y)+distance(y,next)+distance(p,x)+distance(x,n)-distance(prev,x)-distance(x,next)-distance(p,y)-distance(y,n);}
        return delta;
    }
    const auto length=routes[b].size()-(a==b?1:0);
    auto shortened=[&](std::size_t k){if(k==0||k>length)return std::size_t(0);auto index=k-1;if(a==b&&index>=i)++index;return routes[b][index];};
    auto p=shortened(j),n=shortened(j+1);
    return Real(distance(prev,next)-distance(prev,x)-distance(x,next)+distance(p,x)+distance(x,n)-distance(p,n));
}
}
