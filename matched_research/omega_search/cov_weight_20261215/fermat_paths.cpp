// Truncated shortest paths. Distances are divided by epsilon^p in advance.
// Store only rows that were reached. Never allocate a full all-pairs matrix.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

extern "C" int64_t fermat(int n, const int *ptr, const int *cols, const double *w,
                          int64_t capacity, int *outptr, int *out) {
    using node=std::pair<double,int>;
    std::vector<double> dist(n,2.), cheapest(n,2.);
    for(int i=0; i<n; ++i)
        for(int k=ptr[i]; k<ptr[i+1]; ++k)
            if(cols[k]!=i) cheapest[i]=std::min(cheapest[i],w[k]);
    std::vector<int> visited;
    std::priority_queue<node, std::vector<node>, std::greater<node>> heap;
    int64_t count=0;
    outptr[0]=0;
    for(int src=0; src<n; ++src) {
        visited.clear();
        visited.push_back(src);
        heap.emplace(0.,src);
        dist[src]=0.;
        while(!heap.empty()) {
            auto [d,i]=heap.top();
            heap.pop();
            if(d!=dist[i]) continue;
            for(int k=ptr[i]; k<ptr[i+1]; ++k) {
                const int j=cols[k];
                const double alt=d+w[k];
                if(alt>1. || alt>=dist[j]) continue;
                if(dist[j]>1.) visited.push_back(j);
                dist[j]=alt;
                if(alt+cheapest[j]<=1.) heap.emplace(alt,j);
            }
        }
        if(count+visited.size()>capacity) return -1;
        for(int j:visited) {
            dist[j]=2.;
            out[count++]=j;
        }
        outptr[src+1]=static_cast<int>(count);
    }
    return count;
}
