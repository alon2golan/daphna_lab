// Each edge (j,i) represents one candidate i closer than j's initial representative.
// Entries with zero credit still matter when a new representative takes the target.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" int nearest_gain(int n, int first_count, int limit,
    const int64_t* ptr, const int32_t* ids, const float* sim, const int32_t* owner,
    const int32_t* fptr, const int32_t* fids, const int32_t* credit,
    int32_t* order, int64_t* history, int64_t* all,
    const float* embedding, int dim, int variant) {
    if (limit>n || first_count<1 || first_count>=limit || ptr[n]>INT32_MAX) return 1;
    std::vector<int64_t> gain(n,0);
    std::vector<int32_t> value(n,0), weight(ptr[n],0), inv(n+1,0);
    std::vector<bool> active(n,true);
    std::vector<float> bound(n,-std::numeric_limits<float>::infinity());
    for (int u=0;u<first_count;++u) active[order[u]]=false;
    auto score=[embedding,dim,variant](int j, int i, int existing) -> int32_t {
        if(!embedding) return existing;
        if(variant==4 && !existing) return 0;
        const float* a=embedding+j*dim;
        const float* b=embedding+i*dim;
        double dot=0;
        for(int t=0;t<dim;++t) dot+=double(a[t])*double(b[t]);
        return int32_t(std::round(100000*dot))+(variant==3 ? 100000*existing : 0);
    };
    for (int j=0;j<n;++j) {
        auto pos=std::lower_bound(fids+fptr[j],fids+fptr[j+1],owner[j]);
        if (pos!=fids+fptr[j+1] && *pos==owner[j]) value[j]=credit[pos-fids];
        value[j]=score(j,owner[j],value[j]);
        int f=fptr[j];
        for (int e=ptr[j];e<ptr[j+1];++e) {
            int i=ids[e];
            while (f<fptr[j+1] && fids[f]<i) ++f;
            if (f<fptr[j+1] && fids[f]==i) weight[e]=credit[f];
            weight[e]=score(j,i,weight[e]);
            if(variant!=2 || i!=j) gain[i]+=int64_t(weight[e])-value[j];
            ++inv[i+1];
        }
    }
    for (int k=0;k<n;++k) inv[k+1]+=inv[k];
    std::vector<int32_t> next=inv;
    struct Edge {int32_t target;int32_t arc;};
    std::vector<Edge> incoming(ptr[n]);
    for (int j=0;j<n;++j)
        for (int e=ptr[j];e<ptr[j+1];++e)
            incoming[next[ids[e]]++]={j,e};
    for (int s=first_count;s<limit;++s) {
        int i=-1;
        for(int r=0;r<n;++r) {
            if (active[r] && (i<0 || gain[r]>gain[i])) i=r;
            if (all) all[(s-first_count)*n+r]=active[r]?gain[r]:INT64_MIN;
        }
        if(i<0) return 2;
        order[s]=i;
        active[i]=false;
        history[s-first_count]=gain[i];
        for(int k=inv[i];k<inv[i+1];++k) {
            int j=incoming[k].target, arc=incoming[k].arc;
            float change=sim[arc], prev=bound[j];
            if(change<=prev) continue;
            int old=value[j], updated=weight[arc];
            for(int e=ptr[j];e<ptr[j+1];++e) {
                float v=sim[e];
                if(v<=prev || (variant==2 && j==ids[e])) continue;
                // Old edge gain is weight[e] - old. New gain is zero if displaced.
                gain[ids[e]]+=int64_t(old)-(v>change?updated:weight[e]);
            }
            bound[j]=change;
            value[j]=updated;
        }
    }
    return 0;
}
